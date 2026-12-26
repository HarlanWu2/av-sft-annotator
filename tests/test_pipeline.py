"""CPU regression checks with temporary synthetic fixtures."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1] / "pipeline"
sys.path.insert(0, str(CODE))
import pool
from manifest import targets
from exclusions import excluded_question


class PipelineTests(unittest.TestCase):
    def test_questions(self):
        for q in (
            "What happens after the bell rings?",
            "Who appears next on screen?",
            "What plays near the beginning?",
            "What does she do first?",
            "What happens before a car stops?",
            "Who speaks near the end?",
            "Which event is shown midway?",
            "What is the last sound?",
        ):
            self.assertTrue(excluded_question(q), q)
            self.assertFalse(pool.ok({"question": q}))
        for q in (
            "What sound is heard when the door opens?",
            "Who is next to the singer?",
            "Which instrument is playing?",
            "What color is the guitar?",
        ):
            self.assertFalse(excluded_question(q), q)

    def test_dedup_and_rotation(self):
        a = dict(question="What color is the car?", answer="Blue")
        b = dict(question="What color is that car?", answer="Red")
        self.assertTrue(pool.near(a, b))
        self.assertTrue(pool.near(b, a))
        mc = dict(
            a, letter="A", options=["Blue", "Red", "White", "Black"], decision="pass"
        )
        self.assertFalse(pool.ok(dict(mc, predicted=["A", "C"])))
        self.assertTrue(pool.ok(dict(mc, predicted=["A", "A"])))

    def test_resume_and_export(self):
        self.assertEqual(targets(5000), (25000, 7500))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = root / "state" / "records"
            records.mkdir(parents=True)
            manifest = root / "input.jsonl"
            env = dict(
                os.environ, AV_RUN_DIR=tmp, AV_GPUS="0", AV_MANIFEST=str(manifest)
            )
            for var in ("AV_RESERVE", "MINICPM_DIR", "QWEN_DIR"):
                env.pop(var, None)
            ds = []
            questions = [
                "Which animal is shown?",
                "Where does the dog sit?",
                "What color is the car?",
                "Who is playing music?",
                "What is the loud noise?",
                "What happens after lunch?",
            ]
            for i, (q, a) in enumerate(
                zip(questions, ["Dog", "Park", "Blue", "Boy", "Thunder", "Walking"])
            ):
                d = dict(
                    index=i,
                    question=q,
                    answer=a,
                    blind=a,
                    agreement=[0.9, 0.9],
                    support=[0.9, 0.9],
                    decision="pass",
                    score=1.8,
                )
                if i < 2:
                    d.update(
                        letter="A", predicted=["A", "A"], options=[a, "X", "Y", "Z"]
                    )
                ds.append(d)
            with manifest.open("w") as f:
                for i in (1, 2):
                    media = root / f"{i}.dummy"
                    media.write_text(str(i))
                    src = dict(
                        id=str(i),
                        dataset="AVQA",
                        video_path=str(media),
                        duration_sec=10,
                        original_annotations=[dict(question_text="q", answer_text="a")],
                    )
                    print(json.dumps(src), file=f)
                    rec = dict(
                        index=i,
                        video_id=str(i),
                        dataset="AVQA",
                        duration_sec=10,
                        video_path=str(media),
                        visual="v",
                        audio="a",
                        times={"blind": 1},
                        total=1,
                        decisions=ds,
                    )
                    (records / f"{i:04}.json").write_text(json.dumps(rec))
            cmd = [sys.executable, str(CODE / "scheduler.py")]
            for _ in range(2):
                subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
            out = root / "output"
            report = json.loads((out / "progress.json").read_text())
            self.assertEqual(report["export_checks"], "passed")
            self.assertEqual(report["types"], {"mcq": 3, "open": 7})
            self.assertNotIn("temporal", (out / "sft.jsonl").read_text())
            self.assertFalse((root / "state" / "round1").exists())
            manifest.write_text("")
            bad = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("Input changed", bad.stderr)


if __name__ == "__main__":
    unittest.main()
