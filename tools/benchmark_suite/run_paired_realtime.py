#!/usr/bin/env python3

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


CHECKER = Path(__file__).with_name("check_realtime_report.py")


class RunnerError(Exception):
    pass


class BenchmarkExecutionError(RunnerError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_optional(path):
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name") or line.startswith("Hardware"):
                return line.split(":", 1)[-1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def host_metadata(cpu):
    cpufreq = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq")
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": cpu_model(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "scaling_governor": read_optional(cpufreq / "scaling_governor"),
        "scaling_cur_freq_khz": read_optional(cpufreq / "scaling_cur_freq"),
        "load_average": list(os.getloadavg()),
    }


def load_manifest(path):
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RunnerError(f"cannot read manifest: {exc}") from exc
    minimum = manifest.get("minimum_paired_batches")
    if not isinstance(minimum, int) or minimum < 1:
        raise RunnerError("manifest minimum_paired_batches must be a positive integer")
    if not manifest.get("target_id"):
        raise RunnerError("manifest target_id is required")
    return manifest


def validate_executable(path, label):
    resolved = path.resolve()
    if not resolved.is_file():
        raise RunnerError(f"{label} executable does not exist: {resolved}")
    if not os.access(resolved, os.X_OK):
        raise RunnerError(f"{label} executable is not executable: {resolved}")
    return resolved


def run_benchmark(executable, label, batch, args, output_dir, metadata):
    stem = f"{label}-{batch:03d}"
    report_path = output_dir / f"{stem}.csv"
    log_path = output_dir / f"{stem}.log"
    command = [
        str(executable),
        "--runs",
        str(args.runs),
        "--warmup",
        str(args.warmup),
        "--csv",
        str(report_path),
    ]
    metadata["execution_order"].append(stem)
    with log_path.open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        except OSError as exc:
            raise BenchmarkExecutionError(f"cannot execute {stem}: {exc}") from exc
    if result.returncode != 0:
        raise BenchmarkExecutionError(f"{stem} exited {result.returncode}; see {log_path}")
    if not report_path.is_file():
        raise BenchmarkExecutionError(f"{stem} did not produce {report_path}")
    return report_path


def write_metadata(path, metadata):
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(args):
    try:
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            raise RunnerError("CPU affinity is unavailable on this platform")
        available_cpus = os.sched_getaffinity(0)
        if args.cpu not in available_cpus:
            raise RunnerError(f"CPU {args.cpu} is outside available affinity {sorted(available_cpus)}")
        if args.runs <= 0 or args.warmup < 0:
            raise RunnerError("runs must be positive and warmup nonnegative")

        manifest_path = Path(args.manifest).resolve()
        manifest = load_manifest(manifest_path)
        batches = (
            manifest["minimum_paired_batches"] if args.batches is None else args.batches
        )
        if batches < manifest["minimum_paired_batches"]:
            raise RunnerError(
                f"batches {batches} < manifest minimum {manifest['minimum_paired_batches']}"
            )

        baseline = validate_executable(Path(args.baseline_executable), "baseline")
        candidate = validate_executable(Path(args.candidate_executable), "candidate")
        output_dir = Path(args.output_dir).resolve()
        if output_dir.exists():
            raise RunnerError(f"output directory already exists: {output_dir}")
        output_dir.mkdir(parents=True)

        os.sched_setaffinity(0, {args.cpu})
        metadata = {
            "schema_version": 1,
            "target_id": manifest["target_id"],
            "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "completed_at_utc": None,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "host": host_metadata(args.cpu),
            "batches": batches,
            "runs": args.runs,
            "warmup": args.warmup,
            "interleaved": True,
            "baseline_executable": str(baseline),
            "baseline_sha256": sha256_file(baseline),
            "candidate_executable": str(candidate),
            "candidate_sha256": sha256_file(candidate),
            "manifest": str(manifest_path),
            "execution_order": [],
            "checker_exit_code": None,
        }
        metadata_path = output_dir / "run_metadata.json"
        write_metadata(metadata_path, metadata)

        baseline_reports = []
        candidate_reports = []
        for batch in range(batches):
            order = (("baseline", baseline), ("candidate", candidate))
            if batch % 2 == 1:
                order = tuple(reversed(order))
            for label, executable in order:
                report = run_benchmark(executable, label, batch, args, output_dir, metadata)
                if label == "baseline":
                    baseline_reports.append(report)
                else:
                    candidate_reports.append(report)
                write_metadata(metadata_path, metadata)

        gate_path = output_dir / "gate.json"
        checker_log = output_dir / "checker.log"
        command = [sys.executable, str(CHECKER), "--manifest", str(manifest_path)]
        for path in sorted(baseline_reports):
            command.extend(["--baseline", str(path)])
        for path in sorted(candidate_reports):
            command.extend(["--candidate", str(path)])
        command.extend(["--output", str(gate_path)])
        with checker_log.open("w", encoding="utf-8") as log:
            checker = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)

        metadata["checker_exit_code"] = checker.returncode
        metadata["completed_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_metadata(metadata_path, metadata)
        print(f"paired_realtime_gate_exit={checker.returncode} output={output_dir}")
        return checker.returncode
    except BenchmarkExecutionError as exc:
        print(f"paired_realtime_runner=EXECUTION_FAILED\n- {exc}", file=sys.stderr)
        return 3
    except (RunnerError, OSError) as exc:
        print(f"paired_realtime_runner=INVALID\n- {exc}", file=sys.stderr)
        return 2


def main():
    parser = argparse.ArgumentParser(description="Run paired MiniSolver realtime qualification")
    parser.add_argument("--baseline-executable", required=True)
    parser.add_argument("--candidate-executable", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--batches", type=int)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
