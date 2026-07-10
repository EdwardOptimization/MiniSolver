#!/usr/bin/env python3

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKER = REPO_ROOT / "tools" / "benchmark_suite" / "check_realtime_report.py"

FIELDS = [
    "schema_version",
    "source_commit",
    "source_dirty",
    "matrix_backend",
    "compiler_id",
    "compiler_version",
    "build_type",
    "fast_math",
    "native_arch",
    "case",
    "description",
    "runs",
    "warmup",
    "success",
    "success_rate",
    "last_status",
    "last_reason",
    "status_counts",
    "time_mean_ms",
    "time_p50_ms",
    "time_p95_ms",
    "time_p99_ms",
    "time_max_ms",
    "iterations_p50",
    "iterations_p99",
    "iterations_max",
    "cost",
    "max_unscaled_primal_inf",
    "max_dual_inf",
    "max_complementarity_inf",
]


def base_row(commit, p50=1.0, p99=1.2, observed_max=1.3):
    return {
        "schema_version": "1",
        "source_commit": commit,
        "source_dirty": "false",
        "matrix_backend": "MiniMatrix",
        "compiler_id": "GNU",
        "compiler_version": "15.2.0",
        "build_type": "Release",
        "fast_math": "0",
        "native_arch": "1",
        "case": "QUALITY_PLANNER",
        "description": "test",
        "runs": "1000",
        "warmup": "100",
        "success": "true",
        "success_rate": "1.0",
        "last_status": "OPTIMAL",
        "last_reason": "CONVERGED",
        "status_counts": "OPTIMAL=1000",
        "time_mean_ms": str(p50),
        "time_p50_ms": str(p50),
        "time_p95_ms": str(p99 * 0.95),
        "time_p99_ms": str(p99),
        "time_max_ms": str(observed_max),
        "iterations_p50": "8",
        "iterations_p99": "10",
        "iterations_max": "10",
        "cost": "100.0",
        "max_unscaled_primal_inf": "1e-6",
        "max_dual_inf": "1e-6",
        "max_complementarity_inf": "1e-7",
    }


class RealtimeReportCheckerTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.manifest = {
            "schema_version": 1,
            "target_id": "test-host",
            "target": {
                "cpu_or_mcu": "test-cpu",
                "clock_and_governor": "fixed-test-clock",
                "compiler_and_flags": "GNU 15.2.0 -O3",
                "matrix_backend": "MiniMatrix",
            },
            "minimum_paired_batches": 7,
            "bootstrap_samples": 2000,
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
                "cases": {"QUALITY_PLANNER": {"max_iterations": 20}},
            },
            "absolute": {
                "cases": {
                    "QUALITY_PLANNER": {
                        "control_period_ms": 10.0,
                        "max_p99_ms": 2.0,
                        "max_observed_ms": 3.0,
                    }
                }
            },
        }

    def tearDown(self):
        self.tempdir.cleanup()

    def write_report(self, name, row):
        path = self.root / name
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerow(row)
        return path

    def write_manifest(self):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        return path

    def run_checker(self, baseline_rows, candidate_rows):
        baseline_paths = [
            self.write_report(f"baseline-{i}.csv", row) for i, row in enumerate(baseline_rows)
        ]
        candidate_paths = [
            self.write_report(f"candidate-{i}.csv", row) for i, row in enumerate(candidate_rows)
        ]
        output = self.root / "result.json"
        command = [sys.executable, str(CHECKER), "--manifest", str(self.write_manifest())]
        for path in baseline_paths:
            command.extend(["--baseline", str(path)])
        for path in candidate_paths:
            command.extend(["--candidate", str(path)])
        command.extend(["--output", str(output)])
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        payload = json.loads(output.read_text(encoding="utf-8")) if output.exists() else None
        return result, payload

    def paired_rows(self, ratio=1.0):
        baseline = [base_row("base", p50=1.0, p99=1.2) for _ in range(7)]
        candidate = [
            base_row(
                "candidate", p50=1.0 * ratio, p99=1.2 * ratio, observed_max=1.3 * ratio
            )
            for _ in range(7)
        ]
        return baseline, candidate

    def test_comparable_paired_reports_pass(self):
        baseline, candidate = self.paired_rows(ratio=1.01)
        result, payload = self.run_checker(baseline, candidate)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(payload["passed"])

    def test_clear_relative_regression_fails(self):
        baseline, candidate = self.paired_rows(ratio=1.10)
        result, payload = self.run_checker(baseline, candidate)
        self.assertEqual(result.returncode, 1)
        self.assertFalse(payload["passed"])
        self.assertIn("time_p50_ms", " ".join(payload["failures"]))

    def test_noisy_ratio_does_not_fail_without_bootstrap_confidence(self):
        baseline, candidate = self.paired_rows()
        ratios = [0.8, 0.9, 1.04, 1.04, 1.04, 1.2, 1.2]
        for row, ratio in zip(candidate, ratios):
            row["time_p50_ms"] = str(ratio)
            row["time_p95_ms"] = str(1.2 * ratio * 0.95)
            row["time_p99_ms"] = str(1.2 * ratio)
            row["time_max_ms"] = str(1.3 * ratio)
        result, payload = self.run_checker(baseline, candidate)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(payload["passed"])

    def test_quality_regression_fails_even_when_faster(self):
        baseline, candidate = self.paired_rows(ratio=0.8)
        for row in candidate:
            row["success_rate"] = "0.99"
            row["success"] = "false"
        result, payload = self.run_checker(baseline, candidate)
        self.assertEqual(result.returncode, 1)
        self.assertFalse(payload["passed"])
        self.assertIn("success_rate", " ".join(payload["failures"]))

    def test_cost_regression_fails_even_when_timing_passes(self):
        self.manifest["quality"]["cases"]["QUALITY_PLANNER"][
            "max_cost_normalized_increase"
        ] = 0.01
        baseline, candidate = self.paired_rows()
        for row in candidate:
            row["cost"] = "105.0"
        result, payload = self.run_checker(baseline, candidate)
        self.assertEqual(result.returncode, 1)
        self.assertFalse(payload["passed"])
        self.assertIn("max_cost_normalized_increase", " ".join(payload["failures"]))

    def test_build_identity_mismatch_is_invalid_input(self):
        baseline, candidate = self.paired_rows()
        candidate[0]["compiler_version"] = "14.0.0"
        result, payload = self.run_checker(baseline, candidate)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(payload["valid"])
        self.assertIn("compiler_version", " ".join(payload["errors"]))

    def test_dirty_report_is_invalid_input(self):
        baseline, candidate = self.paired_rows()
        candidate[0]["source_dirty"] = "true"
        result, payload = self.run_checker(baseline, candidate)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(payload["valid"])
        self.assertIn("dirty", " ".join(payload["errors"]))

    def test_absolute_deadline_failure_is_blocking(self):
        baseline, candidate = self.paired_rows()
        for row in candidate:
            row["time_p99_ms"] = "2.1"
            row["time_max_ms"] = "2.2"
        result, payload = self.run_checker(baseline, candidate)
        self.assertEqual(result.returncode, 1)
        self.assertFalse(payload["passed"])
        self.assertIn("max_p99_ms", " ".join(payload["failures"]))

    def test_case_set_mismatch_is_invalid_input(self):
        baseline, candidate = self.paired_rows()
        candidate[0]["case"] = "OTHER_CASE"
        result, payload = self.run_checker(baseline, candidate)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(payload["valid"])
        self.assertIn("case set", " ".join(payload["errors"]))


if __name__ == "__main__":
    unittest.main()
