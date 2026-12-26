"""Derive a balanced training subset from the immutable 5k export. No model calls."""

import csv
import json
from collections import Counter
from pathlib import Path

from exclusions import excluded_question
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original 25k export directory")
    source = parser.parse_args().source
    out = source / "regular_subset"
    out.mkdir(exist_ok=True)
    with (source / "review.csv").open() as f:
        review = {r["id"]: r for r in csv.DictReader(f)}
    with (source / "sft.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == len(review) == len({r["id"] for r in rows}) == 25000
    kept, removed = [], {}
    for row in rows:
        key = row["id"]
        q = row["messages"][0]["content"].splitlines()[1]
        assert q == review[key]["question"]
        if row["temporal"] or review[key]["stage"] == "1":
            removed[key] = "original_label"
        elif excluded_question(q):
            removed[key] = "question_filter"
        else:
            kept.append(row)
    # Keep full videos covered. Trim only surplus examples to recover an exact 7:3 split.
    kinds = Counter(r["question_type"] for r in kept)
    counts = Counter(r["video_id"] for r in kept)
    blocks = min(kinds["open"] // 7, kinds["mcq"] // 3)
    targets = {"open": blocks * 7, "mcq": blocks * 3}

    def score(row):
        r = review[row["id"]]
        return float(r["min_agreement"]) + float(r["min_support"]), row["id"]

    for r in sorted(kept, key=score):
        kind, vid = r["question_type"], r["video_id"]
        if kinds[kind] > targets[kind] and counts[vid] > 1:
            removed[r["id"]] = "format_balance"
            kinds[kind] -= 1
            counts[vid] -= 1
    assert kinds == targets and min(counts.values()) > 0
    selected = [r for r in kept if r["id"] not in removed]
    assert len(selected) + len(removed) == len(rows)
    stats = dict(
        qa=len(selected),
        videos=len(counts),
        types=kinds,
        excluded=Counter(removed.values()),
        qa_by_dataset=Counter(r["dataset"] for r in selected),
        videos_by_dataset=Counter(
            {
                ds: len({r["video_id"] for r in selected if r["dataset"] == ds})
                for ds in {r["dataset"] for r in selected}
            }
        ),
    )
    with (out / "sft.pending").open("w") as f:
        for r in selected:
            assert not r["temporal"]
            r.pop("temporal")
            r.pop("temporal_type")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "excluded.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "reason", "question"])
        writer.writerows(
            (key, reason, review[key]["question"]) for key, reason in removed.items()
        )
    (out / "summary.json").write_text(
        json.dumps(stats, sort_keys=True, indent=2) + "\n"
    )
    (out / "sft.pending").replace(out / "sft.jsonl")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
