from pathlib import Path
import sys, json, time, os, math, subprocess, datetime, fcntl
import pool as pl
from manifest import load_inputs, targets

devices = os.environ.get("AV_GPUS", os.environ.get("CUDA_VISIBLE_DEVICES", "0")).split(
    ","
)
devices = [i.strip() for i in devices if i.strip()]
if not devices or len(devices) != len(set(devices)):
    raise ValueError("Select distinct GPUs via AV_GPUS")
nclips = total_goal = mc_goal = 0
base = pl.BASE
out = pl.OUTPUT


def write(p, s):
    tmp = p.with_suffix(".pending")
    tmp.write_text(s)
    tmp.replace(p)


def stamp(name):
    if not (base / name).exists():
        write(base / name, str(time.time()))


def report(phase, **kw):
    data = dict(
        updated=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        phase=phase,
        target_videos=nclips,
        target_qa=total_goal,
        target_open=total_goal - mc_goal,
        target_mcq=mc_goal,
        **kw,
    )
    write(out / "progress.json", json.dumps(data, indent=2) + "\n")


def launch(stage, indices, need_mc=True):
    folder = pl.path(1, stage).parent
    folder.mkdir(exist_ok=True)
    position = "initial" if stage == 0 else f"refill_{stage}"
    ordered = sorted(indices, key=lambda i: -rows[i - 1]["duration_sec"])
    for retry in range(3):
        todo = [i for i in ordered if not pl.path(i, stage).exists()]
        if not todo:
            return
        for var in ("MINICPM_DIR", "QWEN_DIR"):
            if (
                var not in os.environ
                or not (Path(os.environ[var]) / "config.json").is_file()
            ):
                raise ValueError(
                    f"Set {var} to a local model directory containing config.json"
                )
        batches = [todo[g :: len(devices)] for g in range(len(devices))]
        write(
            base / f"jobs{stage}.json",
            json.dumps(dict(batches=batches, need_mc=need_mc)),
        )
        print(
            "starting",
            position,
            "pending",
            len(todo),
            "retry",
            retry,
            time.ctime(),
            flush=True,
        )
        workers = {}
        for g, b in enumerate(batches):
            if not b:
                continue
            with open(base / f"gpu{g}.log", "a") as f:
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=devices[g],
                    HF_HOME=str(base / f"hf{g}"),
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_VERBOSITY="error",
                    OMP_NUM_THREADS="3",
                    OPENBLAS_NUM_THREADS="1",
                    TOKENIZERS_PARALLELISM="false",
                    PYTORCH_ALLOC_CONF="expandable_segments:True",
                )
                workers[g] = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(pl.CODE / "worker.py"),
                        str(g),
                        str(stage),
                    ],
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
        last = time.time()
        prev = -1
        while True:
            running = [g for g, p in workers.items() if p.poll() is None]
            finished = sum(1 for _ in folder.glob("*.json"))
            if finished != prev:
                prev = finished
                last = time.time()
            report(
                position,
                completed_in_stage=finished,
                planned_in_stage=len(indices),
                worker_gpus=running,
                retry=retry,
                elapsed_s=round(time.time() - float((base / "start").read_text())),
            )
            if not running:
                break
            if time.time() - last > 600:
                for g in running:
                    workers[g].kill()
                    workers[g].wait()
                break
            time.sleep(8)
        print("workers", [(g, p.returncode) for g, p in workers.items()], flush=True)
    missing = [i for i in ordered if not pl.path(i, stage).exists()]
    if missing:
        raise RuntimeError(f"Incomplete stage {stage}: {missing[:10]}")


def main():
    global rows, nclips, total_goal, mc_goal
    rows = load_inputs()
    nclips = len(rows)
    total_goal, mc_goal = targets(nclips)
    write(
        out / "sample.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
    )
    stamp("start")
    stamp("go")
    launch(0, list(range(1, nclips + 1)))
    stamp("end")
    stamp("refill_start")
    stamp("begin")
    for stage in range(1, 7):
        report("pooling", after_round=stage - 1)
        sets = pl.load_rounds(stage - 1)
        assert len(sets) == nclips
        p = pl.pool(sets)
        total, mc = pl.capacity(p)
        zero = [i for i, v in p.items() if not v]
        print(
            "pool",
            stage - 1,
            total,
            mc,
            "uncovered",
            len(zero),
            time.ctime(),
            flush=True,
        )
        if total >= total_goal and mc >= mc_goal and not zero:
            break
        if zero and stage in (3, 5):
            reserve = json.loads((base / "reserve.json").read_text())
            used = {r["id"] for r in rows}
            archive = base / "replaced"
            archive.mkdir(exist_ok=True)
            used.update(f.stem for f in archive.glob("*.json"))
            replace = []
            for i in zero:
                old = rows[i - 1]
                new = next(
                    (
                        r
                        for r in reserve
                        if r["bucket"] == old["bucket"] and r["id"] not in used
                    ),
                    None,
                )
                if new is None:
                    continue
                write(archive / (old["id"] + ".json"), json.dumps(sets[i]))
                used.add(new["id"])
                rows[i - 1] = dict(new, seq=i, mcq_quota=old["mcq_quota"])
                for n in range(stage):
                    pl.path(i, n).unlink(missing_ok=True)
                replace.append(i)
            if replace:
                write(base / "sample.json", json.dumps(rows, ensure_ascii=False))
                write(
                    out / "sample.jsonl",
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                )
                launch(0, list(range(1, nclips + 1)))
                sets = pl.load_rounds(stage - 1)
                p = pl.pool(sets)
                total, mc = pl.capacity(p)
                zero = [i for i, v in p.items() if not v]
                if total >= total_goal and mc >= mc_goal and not zero:
                    break
        choices = sorted(
            p, key=lambda ix: (len(p[ix]), sets[ix][0]["duration_sec"], ix)
        )
        count = max(
            len(zero),
            math.ceil((total_goal - total) * 0.65),
            math.ceil((mc_goal - mc) * 2.8),
        )
        if total < total_goal or mc < mc_goal:
            count = max(16, count)
        launch(stage, choices[:count], mc < mc_goal)
    stamp("refill_end")
    report("exporting")
    subprocess.run([sys.executable, str(pl.CODE / "finalize.py"), str(out)], check=True)
    subprocess.run([sys.executable, str(pl.CODE / "verify_export.py")], check=True)
    stats = json.loads((out / "summary.json").read_text())
    report(
        "complete",
        export_checks="passed",
        videos=stats["videos"],
        qa=stats["qa"],
        types=stats["types"],
        wall_s=stats["combined_job_wall_with_load_s"],
        qa_per_clip=stats["qa_per_clip"],
    )


if __name__ == "__main__":
    base.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    lock = (base / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        main()
    except BaseException as e:
        report("error", message=str(e))
        raise
