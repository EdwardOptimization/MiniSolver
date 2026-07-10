#!/usr/bin/env python3

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "tools" / "benchmark_suite" / "run_paired_realtime.py"


FAKE_BENCHMARK = r'''#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--runs", type=int, required=True)
parser.add_argument("--warmup", type=int, required=True)
parser.add_argument("--csv", required=True)
args = parser.parse_args()

label = Path(__file__).stem
with open(os.environ["MINISOLVER_TEST_ORDER_LOG"], "a", encoding="utf-8") as handle:
    handle.write(label + "\n")

ratio = 1.01 if label == "candidate" else 1.0
fields = [
    "schema_version", "source_commit", "source_dirty", "matrix_backend", "compiler_id",
    "compiler_version", "build_type", "fast_math", "native_arch", "case", "description",
    "runs", "warmup", "success", "success_rate", "last_status", "last_reason",
    "status_counts", "time_mean_ms", "time_p50_ms", "time_p95_ms", "time_p99_ms",
    "time_max_ms", "iterations_p50", "iterations_p99", "iterations_max", "cost",
    "max_unscaled_primal_inf", "max_dual_inf", "max_complementarity_inf"
]
row = {
    "schema_version": 1, "source_commit": label, "source_dirty": "false",
    "matrix_backend": "MiniMatrix", "compiler_id": "GNU", "compiler_version": "15.2.0",
    "build_type": "Release", "fast_math": 0, "native_arch": 1,
    "case": "QUALITY_PLANNER", "description": "fake", "runs": args.runs,
    "warmup": args.warmup, "success": "true", "success_rate": 1.0,
    "last_status": "OPTIMAL", "last_reason": "CONVERGED", "status_counts": f"OPTIMAL={args.runs}",
    "time_mean_ms": 1.0 * ratio, "time_p50_ms": 1.0 * ratio,
    "time_p95_ms": 1.1 * ratio, "time_p99_ms": 1.2 * ratio,
    "time_max_ms": 1.3 * ratio, "iterations_p50": 8, "iterations_p99": 10,
    "iterations_max": 10, "cost": 100.0, "max_unscaled_primal_inf": 1e-6,
    "max_dual_inf": 1e-6, "max_complementarity_inf": 1e-7
}
with open(args.csv, "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerow(row)
'''


class PairedRealtimeRunnerTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.order_log = self.root / "order.log"
        self.baseline = self.write_fake("baseline")
        self.candidate = self.write_fake("candidate")
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "target_id": "runner-test",
                    "target": {
                        "cpu_or_mcu": "test-cpu",
                        "clock_and_governor": "test-clock",
                        "compiler_and_flags": "GNU 15.2.0 -O3",
                        "matrix_backend": "MiniMatrix",
                    },
                    "minimum_paired_batches": 2,
                    "bootstrap_samples": 500,
                    "require_clean": True,
                    "relative": {
                        "time_p50_ms": {"max_ratio": 1.03},
                        "time_p99_ms": {"max_ratio": 1.05},
                    },
                    "quality": {
                        "defaults": {
                            "min_success_rate": 1.0,
                            "max_unscaled_primal_inf": 1e-4,
                        },
                        "cases": {},
                    },
                    "absolute": {"cases": {}},
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def write_fake(self, name):
        path = self.root / name
        path.write_text(textwrap.dedent(FAKE_BENCHMARK), encoding="utf-8")
        path.chmod(0o755)
        return path

    def test_runner_pins_cpu_interleaves_and_checks_reports(self):
        output = self.root / "qualification"
        cpu = min(os.sched_getaffinity(0))
        env = dict(os.environ)
        env["MINISOLVER_TEST_ORDER_LOG"] = str(self.order_log)
        result = subprocess.run(
            [
                sys.executable,
                str(RUNNER),
                "--baseline-executable",
                str(self.baseline),
                "--candidate-executable",
                str(self.candidate),
                "--manifest",
                str(self.manifest),
                "--output-dir",
                str(output),
                "--cpu",
                str(cpu),
                "--batches",
                "2",
                "--runs",
                "3",
                "--warmup",
                "1",
            ],
            text=True,
            capture_output=True,
            check=False,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.order_log.read_text(encoding="utf-8").splitlines(),
            ["baseline", "candidate", "candidate", "baseline"],
        )

        gate = json.loads((output / "gate.json").read_text(encoding="utf-8"))
        metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
        self.assertTrue(gate["valid"])
        self.assertTrue(gate["passed"])
        self.assertEqual(metadata["cpu_affinity"], [cpu])
        self.assertEqual(metadata["execution_order"], [
            "baseline-000", "candidate-000", "candidate-001", "baseline-001"
        ])
        self.assertEqual(len(list(output.glob("baseline-*.csv"))), 2)
        self.assertEqual(len(list(output.glob("candidate-*.csv"))), 2)

    def test_zero_batches_is_invalid(self):
        result = subprocess.run(
            [
                sys.executable,
                str(RUNNER),
                "--baseline-executable",
                str(self.baseline),
                "--candidate-executable",
                str(self.candidate),
                "--manifest",
                str(self.manifest),
                "--output-dir",
                str(self.root / "zero-batches"),
                "--cpu",
                str(min(os.sched_getaffinity(0))),
                "--batches",
                "0",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("batches 0", result.stderr)

    def test_benchmark_process_failure_returns_execution_error(self):
        failing = self.root / "failing"
        failing.write_text("#!/bin/sh\nexit 7\n", encoding="utf-8")
        failing.chmod(0o755)
        result = subprocess.run(
            [
                sys.executable,
                str(RUNNER),
                "--baseline-executable",
                str(failing),
                "--candidate-executable",
                str(self.candidate),
                "--manifest",
                str(self.manifest),
                "--output-dir",
                str(self.root / "failed-run"),
                "--cpu",
                str(min(os.sched_getaffinity(0))),
                "--batches",
                "2",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 3)
        self.assertIn("baseline-000 exited 7", result.stderr)


if __name__ == "__main__":
    unittest.main()
