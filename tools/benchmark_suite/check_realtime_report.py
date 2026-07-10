#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path


REQUIRED_FIELDS = {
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
}

COMPARABILITY_FIELDS = (
    "matrix_backend",
    "compiler_id",
    "compiler_version",
    "build_type",
    "fast_math",
    "native_arch",
    "runs",
    "warmup",
)

NUMERIC_FIELDS = (
    "success_rate",
    "time_mean_ms",
    "time_p50_ms",
    "time_p95_ms",
    "time_p99_ms",
    "time_max_ms",
    "iterations_p50",
    "iterations_p99",
    "cost",
    "max_unscaled_primal_inf",
    "max_dual_inf",
    "max_complementarity_inf",
)

INTEGER_FIELDS = ("schema_version", "runs", "warmup", "iterations_max")


class InputError(Exception):
    pass


def parse_bool(value, field, path):
    if value == "true":
        return True
    if value == "false":
        return False
    raise InputError(f"{path}: {field} must be true or false")


def read_report(path):
    path = Path(path)
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = REQUIRED_FIELDS - set(reader.fieldnames or ())
            if missing:
                raise InputError(f"{path}: missing fields {sorted(missing)}")
            raw_rows = list(reader)
    except OSError as exc:
        raise InputError(f"{path}: cannot read report: {exc}") from exc

    if not raw_rows:
        raise InputError(f"{path}: report has no cases")

    rows = {}
    for raw in raw_rows:
        case = raw["case"]
        if not case:
            raise InputError(f"{path}: empty case name")
        if case in rows:
            raise InputError(f"{path}: duplicate case {case}")

        row = dict(raw)
        try:
            for field in INTEGER_FIELDS:
                row[field] = int(raw[field])
            for field in NUMERIC_FIELDS:
                row[field] = float(raw[field])
        except (TypeError, ValueError) as exc:
            raise InputError(f"{path}: invalid numeric field for case {case}: {exc}") from exc
        for field in NUMERIC_FIELDS:
            if not math.isfinite(row[field]):
                raise InputError(f"{path}: nonfinite {field} for case {case}")
        if row["runs"] <= 0 or row["warmup"] < 0 or row["iterations_max"] < 0:
            raise InputError(f"{path}: invalid run/iteration counts for case {case}")
        if not 0 <= row["success_rate"] <= 1:
            raise InputError(f"{path}: success_rate outside [0, 1] for case {case}")
        for field in (
            "time_mean_ms",
            "time_p50_ms",
            "time_p95_ms",
            "time_p99_ms",
            "time_max_ms",
            "iterations_p50",
            "iterations_p99",
            "max_unscaled_primal_inf",
            "max_dual_inf",
            "max_complementarity_inf",
        ):
            if row[field] < 0:
                raise InputError(f"{path}: negative {field} for case {case}")
        if not (
            row["time_p50_ms"]
            <= row["time_p95_ms"]
            <= row["time_p99_ms"]
            <= row["time_max_ms"]
        ):
            raise InputError(f"{path}: timing quantiles are not monotone for case {case}")
        if not row["iterations_p50"] <= row["iterations_p99"] <= row["iterations_max"]:
            raise InputError(f"{path}: iteration quantiles are not monotone for case {case}")
        if raw["fast_math"] not in ("0", "1") or raw["native_arch"] not in ("0", "1"):
            raise InputError(f"{path}: build option flags must be 0 or 1 for case {case}")
        row["success"] = parse_bool(raw["success"], "success", path)
        row["source_dirty"] = parse_bool(raw["source_dirty"], "source_dirty", path)
        rows[case] = row

    first = next(iter(rows.values()))
    if first["schema_version"] != 1:
        raise InputError(f"{path}: report schema_version must be 1")
    if not first["source_commit"]:
        raise InputError(f"{path}: source_commit is empty")
    invariant_fields = (
        "schema_version",
        "source_commit",
        "source_dirty",
        *COMPARABILITY_FIELDS,
    )
    for case, row in rows.items():
        for field in invariant_fields:
            if row[field] != first[field]:
                raise InputError(f"{path}: {field} differs within report at case {case}")

    return {
        "path": str(path),
        "source_commit": first["source_commit"],
        "source_dirty": first["source_dirty"],
        "identity": {field: first[field] for field in COMPARABILITY_FIELDS},
        "cases": rows,
    }


def read_manifest(path):
    path = Path(path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"{path}: cannot read manifest: {exc}") from exc

    if manifest.get("schema_version") != 1:
        raise InputError(f"{path}: manifest schema_version must be 1")
    if not manifest.get("target_id"):
        raise InputError(f"{path}: target_id is required")
    target = manifest.get("target")
    if not isinstance(target, dict):
        raise InputError(f"{path}: target object is required")
    for field in ("cpu_or_mcu", "clock_and_governor", "compiler_and_flags", "matrix_backend"):
        if not isinstance(target.get(field), str) or not target[field]:
            raise InputError(f"{path}: target.{field} is required")
    if target["matrix_backend"] not in ("Eigen", "MiniMatrix"):
        raise InputError(f"{path}: target.matrix_backend must be Eigen or MiniMatrix")
    minimum = manifest.get("minimum_paired_batches", 7)
    samples = manifest.get("bootstrap_samples", 10000)
    if not isinstance(minimum, int) or minimum < 1:
        raise InputError(f"{path}: minimum_paired_batches must be a positive integer")
    if not isinstance(samples, int) or samples < 100:
        raise InputError(f"{path}: bootstrap_samples must be an integer >= 100")

    relative = manifest.get("relative", {})
    if not isinstance(relative, dict):
        raise InputError(f"{path}: relative must be an object")
    for metric, gate in relative.items():
        if not isinstance(gate, dict):
            raise InputError(f"{path}: relative.{metric} must be an object")
        max_ratio = gate.get("max_ratio")
        if not isinstance(max_ratio, (int, float)) or max_ratio <= 0:
            raise InputError(f"{path}: relative.{metric}.max_ratio must be positive")

    quality = manifest.get("quality", {})
    if not isinstance(quality, dict):
        raise InputError(f"{path}: quality must be an object")
    quality_gates = [quality.get("defaults", {})]
    cases = quality.get("cases", {})
    if not isinstance(cases, dict):
        raise InputError(f"{path}: quality.cases must be an object")
    quality_gates.extend(cases.values())
    allowed_quality = {
        "min_success_rate",
        "max_unscaled_primal_inf",
        "max_dual_inf",
        "max_complementarity_inf",
        "max_iterations",
        "max_cost_normalized_increase",
    }
    for gate in quality_gates:
        if not isinstance(gate, dict):
            raise InputError(f"{path}: quality gates must be objects")
        unknown = set(gate) - allowed_quality
        if unknown:
            raise InputError(f"{path}: unknown quality fields {sorted(unknown)}")
        for field, value in gate.items():
            if not isinstance(value, (int, float)) or value < 0:
                raise InputError(f"{path}: quality {field} must be nonnegative")
        if gate.get("min_success_rate", 0) > 1:
            raise InputError(f"{path}: min_success_rate must be <= 1")

    absolute = manifest.get("absolute", {})
    if not isinstance(absolute, dict) or not isinstance(absolute.get("cases", {}), dict):
        raise InputError(f"{path}: absolute.cases must be an object")
    for case, gate in absolute.get("cases", {}).items():
        if not isinstance(gate, dict):
            raise InputError(f"{path}: absolute case {case} must be an object")
        for field in ("control_period_ms", "max_p99_ms", "max_observed_ms"):
            value = gate.get(field)
            if not isinstance(value, (int, float)) or value <= 0:
                raise InputError(f"{path}: absolute.{case}.{field} must be positive")
    return manifest


def validate_report_sets(baselines, candidates, manifest):
    errors = []
    minimum = manifest.get("minimum_paired_batches", 7)
    if len(baselines) != len(candidates):
        errors.append("baseline and candidate batch counts differ")
    if len(baselines) < minimum:
        errors.append(f"need at least {minimum} paired batches, got {len(baselines)}")
    if errors:
        return errors

    reference_cases = set(baselines[0]["cases"])
    reference_identity = baselines[0]["identity"]
    baseline_commit = baselines[0]["source_commit"]
    candidate_commit = candidates[0]["source_commit"]
    require_clean = manifest.get("require_clean", True)
    target_backend = manifest["target"]["matrix_backend"]
    if reference_identity["matrix_backend"] != target_backend:
        errors.append(
            f"target matrix_backend {target_backend} != report "
            f"{reference_identity['matrix_backend']}"
        )

    for group_name, reports, expected_commit in (
        ("baseline", baselines, baseline_commit),
        ("candidate", candidates, candidate_commit),
    ):
        for report in reports:
            if set(report["cases"]) != reference_cases:
                errors.append(f"{report['path']}: {group_name} case set differs")
            if report["identity"] != reference_identity:
                for field, value in reference_identity.items():
                    if report["identity"].get(field) != value:
                        errors.append(
                            f"{report['path']}: {field} differs: "
                            f"{report['identity'].get(field)} != {value}"
                        )
            if report["source_commit"] != expected_commit:
                errors.append(f"{report['path']}: {group_name} source_commit differs")
            if require_clean and report["source_dirty"]:
                errors.append(f"{report['path']}: dirty report is not qualification evidence")
            if require_clean and report["source_commit"] == "unknown":
                errors.append(f"{report['path']}: unknown source commit")

    manifest_cases = set(manifest.get("quality", {}).get("cases", {}))
    manifest_cases.update(manifest.get("absolute", {}).get("cases", {}))
    missing_manifest_cases = manifest_cases - reference_cases
    if missing_manifest_cases:
        errors.append(f"manifest cases absent from reports: {sorted(missing_manifest_cases)}")
    return errors


def percentile(values, probability):
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def bootstrap_lower_bound(ratios, samples, seed_text):
    seed = int.from_bytes(hashlib.sha256(seed_text.encode("utf-8")).digest()[:8], "big")
    rng = random.Random(seed)
    medians = []
    for _ in range(samples):
        sample = [rng.choice(ratios) for _ in ratios]
        medians.append(statistics.median(sample))
    return percentile(medians, 0.025)


def merged_case_gate(manifest, section, case):
    section_data = manifest.get(section, {})
    gate = dict(section_data.get("defaults", {}))
    gate.update(section_data.get("cases", {}).get(case, {}))
    return gate


def evaluate_quality(candidates, manifest, failures, details):
    for case in candidates[0]["cases"]:
        rows = [report["cases"][case] for report in candidates]
        gate = merged_case_gate(manifest, "quality", case)
        case_details = details.setdefault(case, {})

        min_success_rate = min(row["success_rate"] for row in rows)
        all_success_flags = all(row["success"] for row in rows)
        case_details["min_success_rate"] = min_success_rate
        required_success_rate = gate.get("min_success_rate", 1.0)
        if min_success_rate < required_success_rate or not all_success_flags:
            failures.append(
                f"{case}: success_rate {min_success_rate:.9g} < {required_success_rate:.9g} "
                f"or success flag false={not all_success_flags}"
            )

        checks = (
            ("max_unscaled_primal_inf", "max_unscaled_primal_inf"),
            ("max_dual_inf", "max_dual_inf"),
            ("max_complementarity_inf", "max_complementarity_inf"),
            ("max_iterations", "iterations_max"),
        )
        for gate_name, row_name in checks:
            if gate_name not in gate:
                continue
            observed = max(row[row_name] for row in rows)
            case_details[gate_name] = observed
            if observed > gate[gate_name]:
                failures.append(f"{case}: {gate_name} {observed:.9g} > {gate[gate_name]:.9g}")

def evaluate_cost_quality(baselines, candidates, manifest, failures, details):
    for case in baselines[0]["cases"]:
        gate = merged_case_gate(manifest, "quality", case)
        if "max_cost_normalized_increase" not in gate:
            continue
        increases = []
        for baseline, candidate in zip(baselines, candidates):
            baseline_cost = baseline["cases"][case]["cost"]
            candidate_cost = candidate["cases"][case]["cost"]
            increases.append((candidate_cost - baseline_cost) / max(1.0, abs(baseline_cost)))
        observed = max(increases)
        allowed = gate["max_cost_normalized_increase"]
        details.setdefault(case, {})["max_cost_normalized_increase"] = observed
        if observed > allowed:
            failures.append(
                f"{case}: max_cost_normalized_increase {observed:.9g} > {allowed:.9g}"
            )


def evaluate_absolute(candidates, manifest, failures, details):
    absolute_cases = manifest.get("absolute", {}).get("cases", {})
    for case, gate in absolute_cases.items():
        rows = [report["cases"][case] for report in candidates]
        case_details = details.setdefault(case, {})
        checks = (
            ("max_p99_ms", "time_p99_ms"),
            ("max_observed_ms", "time_max_ms"),
        )
        for gate_name, row_name in checks:
            if gate_name not in gate:
                continue
            observed = max(row[row_name] for row in rows)
            case_details[gate_name] = observed
            if observed > gate[gate_name]:
                failures.append(f"{case}: {gate_name} {observed:.9g} > {gate[gate_name]:.9g}")


def evaluate_relative(baselines, candidates, manifest, failures, details):
    relative = manifest.get("relative", {})
    samples = manifest.get("bootstrap_samples", 10000)
    for case in baselines[0]["cases"]:
        case_details = details.setdefault(case, {})
        relative_details = case_details.setdefault("relative", {})
        for metric, gate in relative.items():
            max_ratio = gate.get("max_ratio")
            if not isinstance(max_ratio, (int, float)) or max_ratio <= 0:
                raise InputError(f"relative.{metric}.max_ratio must be positive")
            ratios = []
            for baseline, candidate in zip(baselines, candidates):
                baseline_value = baseline["cases"][case].get(metric)
                candidate_value = candidate["cases"][case].get(metric)
                if not isinstance(baseline_value, (int, float)) or not isinstance(
                    candidate_value, (int, float)
                ):
                    raise InputError(f"relative metric {metric} is not numeric")
                if baseline_value <= 0:
                    raise InputError(f"{case}: baseline {metric} must be positive")
                ratios.append(candidate_value / baseline_value)

            median_ratio = statistics.median(ratios)
            lower_bound = bootstrap_lower_bound(ratios, samples, f"{case}:{metric}")
            relative_details[metric] = {
                "ratios": ratios,
                "median_ratio": median_ratio,
                "bootstrap_95_lower": lower_bound,
                "max_ratio": max_ratio,
            }
            if median_ratio > max_ratio and lower_bound > 1.0:
                failures.append(
                    f"{case}: {metric} median ratio {median_ratio:.6f} > {max_ratio:.6f} "
                    f"and bootstrap lower {lower_bound:.6f} > 1.0"
                )


def run(args):
    payload = {
        "schema_version": 1,
        "valid": False,
        "passed": False,
        "target_id": None,
        "errors": [],
        "failures": [],
        "details": {},
    }
    exit_code = 2
    try:
        manifest = read_manifest(args.manifest)
        payload["target_id"] = manifest["target_id"]
        baselines = [read_report(path) for path in args.baseline]
        candidates = [read_report(path) for path in args.candidate]
        errors = validate_report_sets(baselines, candidates, manifest)
        if errors:
            payload["errors"] = errors
        else:
            payload["valid"] = True
            evaluate_quality(candidates, manifest, payload["failures"], payload["details"])
            evaluate_cost_quality(
                baselines, candidates, manifest, payload["failures"], payload["details"]
            )
            evaluate_absolute(candidates, manifest, payload["failures"], payload["details"])
            evaluate_relative(
                baselines, candidates, manifest, payload["failures"], payload["details"]
            )
            payload["passed"] = not payload["failures"]
            exit_code = 0 if payload["passed"] else 1
    except InputError as exc:
        payload["errors"].append(str(exc))

    if args.output:
        try:
            Path(args.output).write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            print(f"realtime_gate=INVALID\n- cannot write output: {exc}", file=sys.stderr)
            return 2
    stream = sys.stdout if exit_code == 0 else sys.stderr
    if payload["valid"]:
        print(f"realtime_gate={'PASS' if payload['passed'] else 'FAIL'}", file=stream)
        for failure in payload["failures"]:
            print(f"- {failure}", file=stream)
    else:
        print("realtime_gate=INVALID", file=stream)
        for error in payload["errors"]:
            print(f"- {error}", file=stream)
    return exit_code


def main():
    parser = argparse.ArgumentParser(description="Check paired MiniSolver realtime reports")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--baseline", action="append", required=True)
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--output")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
