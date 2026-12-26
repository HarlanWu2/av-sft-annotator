"""Read the local input manifest once and protect resumed jobs from source changes."""

import hashlib
import json
import os
from pathlib import Path
from pool import BASE


def targets(size):
    total = 5 * size
    return total, round(0.30 * total)


def read_manifest(path):
    with path.open(encoding="utf-8") as src:
        if path.suffix == ".json":
            return json.load(src)
        return [json.loads(line) for line in src if line.strip()]


def normalize(row, parent):
    r = dict(row)
    media = (parent / r["video_path"]).resolve()
    if not media.is_file() or not media.stat().st_size:
        raise ValueError(f"Missing or empty clip: {media}")
    r["video_path"] = str(media)
    if not r.get("sha256"):
        with media.open("rb") as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
            r["sha256"] = digest.hexdigest()
    r.setdefault("id", r["dataset"] + "_" + r["sha256"][:16])
    r.setdefault("bucket", r["dataset"])
    if not r["id"] or Path(r["id"]).name != r["id"]:
        raise ValueError("Expected a simple nonempty video id")
    if not 0.5 < float(r["duration_sec"]):
        raise ValueError("Invalid clip duration")
    annotations = r["original_annotations"]
    first = annotations[0]
    match r["dataset"]:
        case "AVCap-Dataset":
            first["metadata"]["gt_caption"]
        case "AVQA":
            first["question_text"], first["answer_text"]
        case "AVSBench":
            first["a_obj"]
            if first.get("split", "train") != "train":
                raise ValueError("Expected AVSBench training split")
        case "OmniCap-IF-54K":
            for a in annotations[:3]:
                a["messages"][1]["content"]
        case _:
            raise ValueError(f"Unsupported source: {r['dataset']}")
    return r


def load_inputs():
    files = [Path(os.environ["AV_MANIFEST"]).resolve()]
    if os.environ.get("AV_RESERVE"):
        files.append(Path(os.environ["AV_RESERVE"]).resolve())
    stamp = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    saved = BASE / "inputs.json"
    if saved.exists():
        if json.loads(saved.read_text()) != stamp:
            raise ValueError("Input changed. Set AV_RUN_DIR to a new directory.")
        return json.loads((BASE / "sample.json").read_text())
    groups = [[normalize(r, p.parent) for r in read_manifest(p)] for p in files]
    rows = groups[0]
    if not rows:
        raise ValueError("Empty manifest")
    for key in ("id", "sha256", "video_path"):
        values = [r[key] for group in groups for r in group]
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate {key} in input or reserve")
    for i, r in enumerate(rows):
        r.update(seq=i + 1, mcq_quota=1 + i % 2)
    (BASE / "sample.json").write_text(json.dumps(rows))
    (BASE / "reserve.json").write_text(json.dumps(groups[1] if len(groups) > 1 else []))
    saved.write_text(json.dumps(stamp))
    return rows
