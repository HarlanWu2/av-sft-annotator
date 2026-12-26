import pool as pl
from manifest import targets
from pathlib import Path
import json, csv, math, sys, re, statistics as st, collections
from collections import Counter

base = pl.BASE
out = Path(sys.argv[1]) if len(sys.argv) > 1 else pl.OUTPUT
out.mkdir(parents=True, exist_ok=True)
S = pl.load_rounds(6)
P = pl.pool(S)
size = len(json.loads((base / "sample.json").read_text()))
assert len(P) == size and all(P.values())
count, mc = pl.capacity(P)
target, n_mc = targets(size)
assert count >= target and mc >= n_mc, (count, mc)


def audio(d):
    return bool(
        re.search(
            r"\b(sound[s]?|heard|audible|hear|listen|voice|say|said|speech|spoken|sing|singing|noise|speaker|speaking|music|song|narrat\w+|audio|melody|pitch|instrumental|rhythm)\b",
            d["question"],
            re.I,
        )
    )


selected = {i: [] for i in S}


def allocate(n, mode):
    opts = []
    for i, items in P.items():
        chosen = {id(d) for (d, kind) in selected[i]}
        available = [
            d
            for d in items
            if id(d) not in chosen and (mode != "mcq" or d.get("letter"))
        ]
        rank = sorted(
            available, key=lambda d: d["score"] + 0.16 * audio(d), reverse=True
        )
        for k, d in enumerate(rank):
            opts.append((k + len(selected[i]), -d["score"] - 0.16 * audio(d), i, d))
    for _, _, i, d in sorted(opts, key=lambda x: x[:3])[:n]:
        selected[i].append((d, mode))


allocate(n_mc, "mcq")
allocate(target - n_mc, "open")


def dump(name, rows):
    (out / name).write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in rows)
    )


def sheet(name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


qa = []
vs = []
ts = []
review = []
audit = []
for i, rounds in sorted(S.items()):
    x = rounds[0]
    v = {
        k: x[k]
        for k in (
            "index",
            "video_id",
            "dataset",
            "duration_sec",
            "video_path",
            "visual",
            "audio",
        )
    }
    assert all(z["video_id"] == x["video_id"] for z in rounds)
    v["qa_pairs"] = []
    for j, (d, mode) in enumerate(
        sorted(selected[i], key=lambda z: z[1], reverse=True), 1
    ):
        assert pl.ok(d) and min(d["agreement"] + d["support"]) > 0.5
        q = d["question"]
        a = d["answer"]
        opts = d.get("options", []) if mode == "mcq" else []
        uid = x["video_id"] + f"_regular_{j:02d}"
        prompt = "<video>\n" + q
        target_text = a
        letter = ""
        if opts:
            letter = d["letter"]
            assert (
                len({pl.norm(o) for o in opts}) == 4
                and opts["ABCD".index(letter)] == a
                and d["predicted"] == [letter, letter]
            )
            prompt += (
                "\n"
                + "\n".join(f"{l}. {o}" for l, o in zip("ABCD", opts))
                + "\nChoose one option. Answer with the letter and the full option text."
            )
            target_text = letter + ". " + a
        assert (
            q.endswith("?")
            and a
            and not re.search(
                r"(?i)\b(how many|how often|number of|how frequently)\b|[\u3400-\u9fff]",
                prompt + target_text,
            )
        )
        qa.append(
            dict(
                id=uid,
                video_id=x["video_id"],
                dataset=x["dataset"],
                duration_sec=x["duration_sec"],
                videos=[x["video_path"]],
                question_type=mode,
                messages=[
                    dict(role="user", content=prompt),
                    dict(role="assistant", content=target_text),
                ],
            )
        )
        v["qa_pairs"].append(
            dict(
                id=uid,
                kind=mode,
                question=q,
                answer=a,
                options=opts,
                letter=letter,
                blind=d["blind"],
                agreement=d["agreement"],
                support=d["support"],
                stage=d["round"],
                source_index=d["index"],
            )
        )
        review.append(
            dict(
                clip=i,
                id=uid,
                dataset=x["dataset"],
                kind=mode,
                question=q,
                answer=a,
                options=" | ".join(opts),
                letter=letter,
                blind=d["blind"],
                min_agreement=round(min(d["agreement"]), 5),
                min_support=round(min(d["support"]), 5),
                pass_order_1=d["predicted"][0] if opts else "",
                pass_order_2_mapped=d["predicted"][1] if opts else "",
                stage=d["round"],
                source_index=d["index"],
            )
        )
    times = {k: sum(z["times"].get(k, 0) for z in rounds) for k in x["times"]}
    total = sum(z["total"] for z in rounds)
    v["total"] = round(total, 3)
    vs.append(v)
    audit.append(dict(index=i, video_id=x["video_id"], rounds=rounds))
    ts.append(
        dict(
            clip=i,
            video_id=x["video_id"],
            dataset=x["dataset"],
            duration_sec=x["duration_sec"],
            first_s=round(x["total"], 4),
            refill_s=round(total - x["total"], 4),
            total_s=round(total, 4),
            refill_rounds=len(rounds) - 1,
            **{k + "_s": round(v, 4) for k, v in times.items()},
            candidates=sum(len(z["decisions"]) for z in rounds),
            eligible=len(P[i]),
            exported=len(selected[i]),
            open=sum(k == "open" for _, k in selected[i]),
            mcq=sum(k == "mcq" for _, k in selected[i]),
        )
    )
assert Counter(x["question_type"] for x in qa) == {"mcq": n_mc, "open": target - n_mc}
assert len({v["video_id"] for v in vs}) == size
assert {v["video_id"] for v in vs} == {x["video_id"] for x in qa}
assert len(qa) == target == len({x["id"] for x in qa})
for v in vs:
    assert Path(v["video_path"]).is_file()
    for k, d in enumerate(v["qa_pairs"]):
        assert all(not pl.near(d, z) for z in v["qa_pairs"][:k])
dump("sft.pending", qa)
dump("videos.jsonl", vs)
dump("audit.jsonl", audit)
sheet("review.csv", review)
sheet("timings.csv", ts)


def describe(t):
    if not t:
        return {"videos": 0, "qa": 0}
    sec = sorted(v["total_s"] for v in t)
    return dict(
        videos=len(t),
        qa=sum(v["exported"] for v in t),
        mean_qa=st.mean(v["exported"] for v in t),
        mean_sec=round(st.mean(sec), 3),
        p50_sec=round(st.median(sec), 3),
        p95_sec=sec[math.ceil(len(sec) * 0.95) - 1],
        max_sec=max(sec),
        within_15s=sum(x <= 15 for x in sec),
    )


def readfloat(name):
    return float((base / name).read_text())


result = describe(ts)
result.update(
    types=Counter(z["question_type"] for z in qa),
    candidate_count=sum(x["candidates"] for x in ts),
    eligible=count,
    eligible_mc=mc,
    first_pool=pl.capacity(pl.pool(pl.load_rounds(0))),
    qa_per_clip=Counter(x["exported"] for x in ts),
    timing_by_dataset={
        ds: describe([x for x in ts if x["dataset"] == ds])
        for ds in sorted(set(x["dataset"] for x in ts))
    },
    timing_by_duration={
        "under_30": describe([x for x in ts if x["duration_sec"] < 30]),
        "30_to_60": describe([x for x in ts if x["duration_sec"] >= 30]),
    },
    avg_stage_sec={
        k: round(st.mean(x[k + "_s"] for x in ts), 3) for k in S[1][0]["times"]
    },
    refill_clips=sum(x["refill_rounds"] > 0 for x in ts),
    refill_count=sum(x["refill_rounds"] for x in ts),
    refill_per_clip_s=round(st.mean(x["refill_s"] for x in ts), 3),
    first_pass_s=round(st.mean(x["first_s"] for x in ts), 3),
    first_wall_s=round(readfloat("end") - readfloat("go"), 3),
    refill_wall_s=round(readfloat("refill_end") - readfloat("begin"), 3),
    combined_job_wall_with_load_s=round(
        readfloat("end")
        - readfloat("start")
        + readfloat("refill_end")
        - readfloat("refill_start"),
        3,
    ),
    selected_from_refill=sum(x["stage"] > 0 for x in review),
    mcq_labels=Counter(z["letter"] for z in review if z["letter"]),
    note="All outputs were selected automatically. Scores measure agreement with model-generated descriptions and answers. They do not measure factual accuracy. Per-video seconds include all attempts. Job wall times exclude the gap between jobs, packaging and previews.",
)
(out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
(out / "sft.pending").replace(out / "sft.jsonl")
print(json.dumps(result, indent=2))
