"""Screen locally indexed training clips before annotation. Requires FFmpeg."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import av
import numpy as np
from manifest import normalize, read_manifest

BINS = {
    "AVCap-Dataset": [(9.5, 10.5, "c", 500), (10.5, 15, "z", 250), (15, 30, "m", 1000)],
    "AVQA": [(9.5, 10.5, "q", 1250)],
    "AVSBench": [(9.5, 10.5, "s", 750)],
    "OmniCap-IF-54K": [(30, 60, "o", 1250)],
}
QUOTA = {k: n for bins in BINS.values() for _, _, k, n in bins}


def inspect_clip(row, parent):
    path = (parent / row["video_path"]).resolve()
    with av.open(str(path)) as f:
        d = f.duration / av.time_base
        video, audio = f.streams.video[0], f.streams.audio[0]
        vd, ad = (float(st.duration * st.time_base) for st in (video, audio))
    if abs(vd - d) >= 0.35 or abs(ad - d) >= 0.35:
        return
    bucket = next(
        (
            k
            for lo, hi, k, _ in BINS[row["dataset"]]
            if lo <= d and (d < hi or d == hi == 60)
        ),
        None,
    )
    if not bucket:
        return
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            os.environ.get("FFMPEG", "ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-err_detect",
            "explode",
            "-threads",
            "2",
            "-filter_threads",
            "1",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            "scale=16:16:flags=area,format=gray",
            "-fps_mode",
            "passthrough",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            td + "/v",
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "s16le",
            td + "/a",
        ]
        result = subprocess.run(cmd, stderr=subprocess.PIPE, timeout=150, check=True)
        if result.stderr:
            return
        a = np.fromfile(td + "/a", dtype="<i2")
        v = np.fromfile(td + "/v", dtype="uint8").reshape(-1, 256)
    if (
        len(v) < d * 0.95
        or abs(len(a) / 8000 - d) > max(0.35, d * 0.03)
        or np.std(a) < 5
        or np.mean(v.std(axis=0)) < 1
    ):
        return
    x = v[np.linspace(0, len(v) - 1, 16).astype(int)]
    sig = int.from_bytes(
        np.packbits(x > x.mean(axis=1, keepdims=True)).tobytes(), "big"
    )
    item = normalize(
        dict(
            row,
            sha256=None,
            duration_sec=d,
            bucket=bucket,
            video_duration_sec=vd,
            audio_duration_sec=ad,
            frames=len(v),
        ),
        parent,
    )
    return item, hashlib.sha256(a).digest(), hashlib.sha256(v).digest(), sig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--quota-5000", action="store_true")
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    random.Random(20261228).shuffle(rows)

    def check(row):
        try:
            return inspect_clip(row, args.manifest.parent)
        except (ValueError, OSError, TypeError, subprocess.SubprocessError) as e:
            print("Rejected", row["video_path"], str(e)[:200], file=sys.stderr)

    counts = Counter()
    seen = set()
    signatures = []
    accepted, spares = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as workers:
        for result in workers.map(check, rows):
            if not result:
                continue
            item, ah, vh, sig = result
            k = item["bucket"]
            if args.quota_5000 and counts[k] >= QUOTA[k] + 20:
                continue
            keys = {item["sha256"], item["video_path"], item["id"], ah, vh}
            if item.get("source_video_id"):
                keys.add(item["source_video_id"])
            if seen.intersection(keys) or any(
                (sig ^ s).bit_count() < 205 for s in signatures
            ):
                continue
            seen.update(keys)
            signatures.append(sig)
            (spares if args.quota_5000 and counts[k] >= QUOTA[k] else accepted).append(
                item
            )
            counts[k] += 1
    print("Accepted", len(accepted), "reserves", len(spares), "by bucket", dict(counts))
    if not accepted or args.quota_5000 and len(accepted) != 5000:
        raise SystemExit("Insufficient usable clips")
    args.destination.mkdir(parents=True, exist_ok=False)
    for name, data in [("sample", accepted), ("reserve", spares)]:
        with (args.destination / (name + ".jsonl")).open("w") as f:
            for row in data:
                print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
