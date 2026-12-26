from pool import OUTPUT as out
import json, collections, itertools, os
from manifest import targets
from pool import near
from exclusions import excluded_question


def lines(name):
    with open(out / (name + ".jsonl")) as f:
        for l in f:
            yield json.loads(l)


stats = json.loads((out / "summary.json").read_text())
sources = {x["id"]: x for x in lines("sample")}
size = stats["videos"]
target, mc = targets(size)
assert len(sources) == len(set(x["sha256"] for x in sources.values())) == size
rows = {r["id"]: r for r in lines("sft")}
assert len(rows) == target == sum(1 for r in lines("sft"))
assert collections.Counter(x["question_type"] for x in rows.values()) == {
    "mcq": mc,
    "open": target - mc,
}
for v, a in itertools.zip_longest(lines("videos"), lines("audit")):
    src = sources.pop(v["video_id"])
    assert (
        v["video_id"] == a["video_id"]
        and v["qa_pairs"]
        and v["video_path"] == src["video_path"]
        and os.path.getsize(src["video_path"]) > 0
    )
    pool = {(d["round"], d["index"]): d for rr in a["rounds"] for d in rr["decisions"]}
    for q in v["qa_pairs"]:
        d = pool[q["stage"], q["source_index"]]
        assert (
            d["decision"] == "pass"
            and d["question"] == q["question"]
            and d["answer"] == q["answer"]
        )
        r = rows.pop(q["id"])
        assert (
            r["videos"] == [src["video_path"]]
            and r["video_id"] == v["video_id"]
            and not excluded_question(q["question"])
        )
        u, y = r["messages"]
        assert (
            u["role"] == "user"
            and y["role"] == "assistant"
            and u["content"].startswith("<video>\n" + q["question"])
        )
        assert all(not c.isalpha() or c.isascii() for c in u["content"] + y["content"])
        if q["kind"] == "mcq":
            assert (
                d["predicted"] == [q["letter"]] * 2
                and d["options"]["ABCD".index(q["letter"])] == q["answer"]
            )
            assert y["content"] == q["letter"] + ". " + q["answer"]
        else:
            assert y["content"] == q["answer"]
    for x, z in itertools.combinations(v["qa_pairs"], 2):
        assert not near(x, z) and not near(z, x)
assert not sources and not rows
