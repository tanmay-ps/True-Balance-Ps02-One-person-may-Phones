"""Integration & CLI tests for end-to-end PS-02 pipeline (Layers 1–7)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detector.model import DEFAULT_MODEL_DIR  # noqa: E402


def _read_scores_csv(path: Path) -> tuple[list[str], list[tuple[str, float, str]]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [(r[0], float(r[1]), r[2]) for r in reader]
    return header, rows


class TestPipelineCLI(unittest.TestCase):
    def _verify_output(self, input_csv: Path, output_csv: Path) -> list[tuple[str, float, str]]:
        with input_csv.open(encoding="utf-8", newline="") as f:
            in_ids = [r["application_id"] for r in csv.DictReader(f)]
        header, rows = _read_scores_csv(output_csv)
        self.assertEqual(header, ["application_id", "fraud_score", "ring_id"])
        self.assertEqual(len(rows), len(in_ids))
        out_ids = [r[0] for r in rows]
        self.assertEqual(len(set(out_ids)), len(in_ids))
        self.assertEqual(set(out_ids), set(in_ids))
        for _, score, ring_id in rows:
            self.assertTrue(np.isfinite(score))
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            if ring_id:
                self.assertTrue(ring_id.startswith("G"))
        return rows

    def test_sample_cli_determinism_and_explain(self) -> None:
        sample_in = ROOT / "sample" / "applications.csv"
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            out1 = td_path / "scores1.csv"
            out2 = td_path / "scores2.csv"
            explain = td_path / "explain.json"
            empty_model_dir = td_path / "no_model"
            empty_model_dir.mkdir()

            # Cold-start ECOD fallback on sample/.
            proc_fb = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--input", str(sample_in),
                    "--output", str(out1),
                    "--model-dir", str(empty_model_dir),
                    "--explain-out", str(explain),
                    "--print-timings",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("ecod_fallback", proc_fb.stdout)
            rows1 = self._verify_output(sample_in, out1)
            with explain.open(encoding="utf-8") as f:
                exp_data = json.load(f)
            self.assertIn("summary", exp_data)
            self.assertIn("rings", exp_data)
            self.assertEqual(exp_data["summary"]["total_applications"], 200)

            # Repeat run produces byte-identical scores.csv.
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--input", str(sample_in),
                    "--output", str(out2),
                    "--model-dir", str(empty_model_dir),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(out1.read_text(encoding="utf-8"), out2.read_text(encoding="utf-8"))
            self.assertEqual(len(rows1), 200)

    def test_testcases_5k_cli_schema_determinism_and_latency(self) -> None:
        tc_in = ROOT / "testcases" / "applications.csv"
        if not tc_in.exists():
            self.skipTest("testcases/applications.csv not present")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            out1 = td_path / "scores1.csv"
            out2 = td_path / "scores2.csv"
            explain = td_path / "explain.json"

            cmd = [
                sys.executable,
                str(ROOT / "run.py"),
                "--input", str(tc_in),
                "--output", str(out1),
                "--model-dir", str(ROOT / DEFAULT_MODEL_DIR),
                "--explain-out", str(explain),
                "--print-timings",
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            wall_s = time.perf_counter() - t0
            print(f"\n5k CLI stdout: {proc.stdout.strip()} | subprocess_wall={wall_s:.2f}s")
            self._verify_output(tc_in, out1)

            with explain.open(encoding="utf-8") as f:
                exp = json.load(f)
            self.assertEqual(exp["summary"]["total_applications"], 5000)
            self.assertGreaterEqual(len(exp["rings"]), 1)
            sample_ring = exp["rings"][0]
            for key in (
                "ring_id",
                "member_ids",
                "bipartite_edges",
                "shared_entity_counts",
                "time_span_mins",
                "max_branch_poisson_surprise",
                "cluster_risk_p75",
                "top_ecod_drivers",
                "plain_english_summary",
            ):
                self.assertIn(key, sample_ring)

            # Check internal pipeline latency budget < 5s (5000 ms).
            self.assertLess(exp["summary"]["timings_ms"]["total"], 5000.0)

            # Determinism across repeated runs.
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--input", str(tc_in),
                    "--output", str(out2),
                    "--model-dir", str(ROOT / DEFAULT_MODEL_DIR),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(out1.read_text(encoding="utf-8"), out2.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
