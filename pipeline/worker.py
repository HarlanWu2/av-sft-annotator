"""Execute one local shard and checkpoint each completed video."""

import json
import sys
import time
import traceback
import torch
from pilot import ROOT, rows, run
from refill import extra
import pool as pl

rank = int(sys.argv[1])
stage = int(sys.argv[2])
plan = json.loads((ROOT / f"jobs{stage}.json").read_text())
print("ready", stage, rank, time.time(), flush=True)
for ix in plan["batches"][rank]:
    fp = pl.path(ix, stage)
    if fp.exists():
        continue
    try:
        if not stage:
            r = rows[ix - 1]
            assert r["seq"] == ix
            out = run(r, ix)
        else:
            rr = pl.history(ix, stage - 1)
            prior = pl.pool({ix: rr})[ix]
            out = extra(ix, stage, rr, prior, plan["need_mc"])
        assert out["video_id"] == rows[ix - 1]["id"]
        tmp = fp.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False))
        tmp.replace(fp)
        print(
            "done", stage, ix, round(out["total"], 3), len(out["decisions"]), flush=True
        )
    except Exception:
        print("failed", stage, ix, flush=True)
        traceback.print_exc()
        torch.cuda.empty_cache()
