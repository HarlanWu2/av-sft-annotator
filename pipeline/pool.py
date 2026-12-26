from exclusions import excluded_question
import json, re, difflib, collections, os
from pathlib import Path

CODE = Path(__file__).resolve().parent
RUN = (
    Path(os.environ.get("AV_RUN_DIR", CODE.parent / "runs" / "default"))
    .expanduser()
    .resolve()
)
BASE = RUN / "state"
OUTPUT = RUN / "output"


def norm(x):
    return re.sub(r"^(?:the |an? )", "", re.sub("[^a-z0-9 ]", "", x.lower()).strip())


def near(a, b):
    x, y = norm(a["answer"]), norm(b["answer"])
    if x == y or min(len(x), len(y)) >= 4 and (x in y or y in x):
        return True
    qa, qb = norm(a["question"]), norm(b["question"])
    # SequenceMatcher can break ties differently when the order is reversed.
    # Keep the threshold identical in pooling and final export, in both orders.
    fwd = difflib.SequenceMatcher(None, qa, qb)
    if fwd.real_quick_ratio() < 0.85 or fwd.quick_ratio() < 0.85:
        return False
    return fwd.ratio() >= 0.85 or difflib.SequenceMatcher(None, qb, qa).ratio() >= 0.85


def english(d):
    q = d["question"]
    t = " ".join([q, d["answer"], *d.get("options", [])])
    return (
        bool(re.match(r"^(Who|What|Where|When|Which|How|Whose)\b", q))
        and all(not c.isalpha() or c.isascii() for c in t)
        and not re.search(
            r"\b(how many|how often|number of|how frequently|how much)\b", t, re.I
        )
        and (not d.get("letter") or len({norm(o) for o in d["options"]}) == 4)
    )


def ok(d):
    return (
        not excluded_question(d["question"])
        and english(d)
        and d["decision"] == "pass"
        and not d.get("flags")
        and not d.get("flag_duplicate")
        and (not d.get("letter") or d["predicted"] == [d["letter"]] * 2)
    )


def load_rounds(stage):
    sets = {}
    for n in range(stage + 1):
        for p in sorted(
            (BASE / ("records" if n == 0 else "round" + str(n))).glob("*.json")
        ):
            x = json.loads(p.read_text())
            ix = x["index"]
            sets.setdefault(ix, []).append(x)
            for d in x["decisions"]:
                d["round"] = n
    return sets


def pool(sets):
    keep = {}
    for ix, rr in sets.items():
        good = [d for x in rr for d in x["decisions"] if ok(d)]
        keep[ix] = []
        for d in sorted(
            good, key=lambda z: z["score"] + 0.06 * bool(z.get("letter")), reverse=True
        ):
            if not any(near(d, y) for y in keep[ix]):
                keep[ix].append(d)
    return keep


def capacity(p):
    return sum(map(len, p.values())), sum(
        bool(d.get("letter")) for v in p.values() for d in v
    )


if __name__ == "__main__":
    import sys

    p = pool(load_rounds(int(sys.argv[1])))
    print(
        "videos",
        len(p),
        "total and MC eligible",
        capacity(p),
        "counts",
        collections.Counter(map(len, p.values())),
    )


def path(i, stage):
    return BASE / ("records" if not stage else f"round{stage}") / f"{i:04}.json"


def history(i, stage):
    out = []
    for n in range(stage + 1):
        f = path(i, n)
        if f.exists():
            r = json.loads(f.read_text())
            for d in r["decisions"]:
                d["round"] = n
            out.append(r)
    return out
