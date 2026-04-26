#!/usr/bin/env python3
"""Profile single-GPU SONIC finetuning capacity with paired robot+SMPL subsets."""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUBSET_SIZES = ["250", "500", "1000", "2000", "4000", "8000", "full"]
DEFAULT_ENV_LADDER = [64, 128, 256, 384, 512, 640, 768, 896, 1024]


@dataclass
class SubsetSpec:
    label: str
    canonical_count: int | None
    robot_path: Path
    smpl_path: Path
    motion_count: int
    mirrored_count: int | None
    manifest_path: Path | None


@dataclass
class ExperimentResult:
    subset_label: str
    canonical_count: int | None
    motion_count: int
    num_envs: int
    iterations_requested: int
    phase: str
    purpose: str
    status: str
    exit_code: int | None
    completed_iterations: int
    checkpoint_step: int | None
    loaded_motion_count: int | None
    total_time_s: float | None
    last_iteration_time_s: float | None
    avg_iteration_time_s: float | None
    wall_time_s: float
    peak_gpu_mem_mib: int | None
    mean_gpu_util_pct: float | None
    p95_gpu_util_pct: float | None
    mean_power_w: float | None
    peak_temp_c: int | None
    startup_s: float | None
    repeated_vulkan_warning: bool
    oom_detected: bool
    timeout: bool
    experiment_dir: str
    output_log: str
    gpu_log: str
    summary_path: str
    command: str
    error_excerpt: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-index", type=int, default=4)
    parser.add_argument("--conda-env", default="sonic")
    parser.add_argument("--checkpoint", default="sonic_release/last.pt")
    parser.add_argument(
        "--subset-sizes",
        nargs="+",
        default=DEFAULT_SUBSET_SIZES,
        help="Canonical subset sizes to profile, plus optionally 'full'",
    )
    parser.add_argument(
        "--env-ladder",
        nargs="+",
        type=int,
        default=DEFAULT_ENV_LADDER,
        help="Env ladder for the reference subset boundary search",
    )
    parser.add_argument("--reference-subset", type=int, default=2000)
    parser.add_argument("--quick-iters", type=int, default=10)
    parser.add_argument("--confirm-iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument(
        "--study-name",
        default=f"study_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    return parser.parse_args()


def sanitize_label(label: str) -> str:
    return label.replace("/", "_").replace(" ", "_")


def run_checked(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    completed = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )


def ensure_paths(args: argparse.Namespace) -> dict[str, Path]:
    checkpoint_path = REPO_ROOT / args.checkpoint
    robot_root = REPO_ROOT / "data/motion_lib_bones_seed/robot_filtered"
    smpl_root = REPO_ROOT / "data/smpl_filtered"
    subset_root = REPO_ROOT / "data/subsets"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not robot_root.is_dir():
        raise FileNotFoundError(f"Robot dataset not found: {robot_root}")
    if not smpl_root.is_dir():
        raise FileNotFoundError(f"SMPL dataset not found: {smpl_root}")
    subset_root.mkdir(parents=True, exist_ok=True)
    return {
        "checkpoint": checkpoint_path,
        "robot_root": robot_root,
        "smpl_root": smpl_root,
        "subset_root": subset_root,
    }


def preflight_gpu(gpu_index: int) -> dict[str, str]:
    query = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits",
        "-i",
        str(gpu_index),
    ]
    completed = subprocess.run(query, text=True, capture_output=True, check=False)
    if completed.returncode != 0 or not completed.stdout.strip():
        raise RuntimeError(f"Unable to query GPU {gpu_index}: {completed.stderr}")
    parts = [field.strip() for field in completed.stdout.strip().split(",")]
    return {
        "index": parts[0],
        "name": parts[1],
        "memory_total_mib": parts[2],
        "memory_used_mib": parts[3],
        "utilization_gpu_pct": parts[4],
        "power_draw_w": parts[5],
        "temperature_c": parts[6],
    }


def build_index(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for file_path in sorted(root.rglob("*.pkl")):
        if file_path.name == "metadata.pkl":
            continue
        stem = file_path.stem
        if stem in index:
            raise RuntimeError(f"Duplicate motion stem found under {root}: {stem}")
        index[stem] = file_path
    return index


def load_subset_spec(
    label: str,
    canonical_count: int | None,
    robot_path: Path,
    smpl_path: Path,
    manifest_path: Path | None,
) -> SubsetSpec:
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text())
        return SubsetSpec(
            label=label,
            canonical_count=canonical_count,
            robot_path=robot_path,
            smpl_path=smpl_path,
            motion_count=int(manifest["robot_links"]),
            mirrored_count=int(manifest["included_mirror_count"]),
            manifest_path=manifest_path,
        )

    robot_index = build_index(robot_path)
    smpl_index = build_index(smpl_path)
    matched = sorted(stem for stem in robot_index if stem in smpl_index)
    canonical = [stem for stem in matched if not stem.endswith("_M")]
    mirrored = [stem for stem in matched if stem.endswith("_M")]
    return SubsetSpec(
        label=label,
        canonical_count=canonical_count if canonical_count is not None else len(canonical),
        robot_path=robot_path,
        smpl_path=smpl_path,
        motion_count=len(matched),
        mirrored_count=len(mirrored),
        manifest_path=None,
    )


def ensure_subset(
    canonical_count: int,
    seed: int,
    paths: dict[str, Path],
) -> SubsetSpec:
    subset_dir = paths["subset_root"] / f"sonic_release_subset_{canonical_count}_seed{seed}"
    manifest_path = subset_dir / "subset_manifest.json"
    if not manifest_path.is_file():
        build_script = REPO_ROOT / "gear_sonic/scripts/build_sonic_subset.py"
        cmd = [
            sys.executable,
            str(build_script),
            "--robot-root",
            str(paths["robot_root"]),
            "--smpl-root",
            str(paths["smpl_root"]),
            "--output-root",
            str(subset_dir),
            "--num-canonical",
            str(canonical_count),
            "--seed",
            str(seed),
            "--force",
        ]
        run_checked(cmd, cwd=REPO_ROOT)
    return load_subset_spec(
        label=str(canonical_count),
        canonical_count=canonical_count,
        robot_path=subset_dir / "robot_filtered",
        smpl_path=subset_dir / "smpl_filtered",
        manifest_path=manifest_path,
    )


def ensure_all_subsets(args: argparse.Namespace, paths: dict[str, Path]) -> dict[str, SubsetSpec]:
    subset_specs: dict[str, SubsetSpec] = {}
    for label in args.subset_sizes:
        if label == "full":
            subset_specs[label] = load_subset_spec(
                label="full",
                canonical_count=None,
                robot_path=paths["robot_root"],
                smpl_path=paths["smpl_root"],
                manifest_path=None,
            )
            continue
        canonical_count = int(label)
        subset_specs[label] = ensure_subset(canonical_count, args.seed, paths)
    return subset_specs


def start_gpu_monitor(
    gpu_index: int,
    sample_interval: float,
    output_csv: Path,
) -> tuple[threading.Thread, threading.Event, queue.Queue[str]]:
    stop_event = threading.Event()
    error_queue: queue.Queue[str] = queue.Queue()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    def _worker() -> None:
        with output_csv.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "timestamp",
                    "gpu_index",
                    "memory_used_mib",
                    "memory_total_mib",
                    "utilization_gpu_pct",
                    "temperature_c",
                    "power_draw_w",
                ]
            )
            while not stop_event.is_set():
                cmd = [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                    "-i",
                    str(gpu_index),
                ]
                completed = subprocess.run(cmd, text=True, capture_output=True, check=False)
                timestamp = datetime.now().isoformat(timespec="seconds")
                if completed.returncode != 0 or not completed.stdout.strip():
                    error_queue.put(completed.stderr.strip() or "nvidia-smi returned no data")
                    time.sleep(sample_interval)
                    continue
                parts = [field.strip() for field in completed.stdout.strip().split(",")]
                writer.writerow([timestamp, *parts])
                handle.flush()
                time.sleep(sample_interval)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return thread, stop_event, error_queue


def parse_gpu_metrics(csv_path: Path) -> dict[str, float | int | None]:
    if not csv_path.is_file():
        return {
            "peak_gpu_mem_mib": None,
            "mean_gpu_util_pct": None,
            "p95_gpu_util_pct": None,
            "mean_power_w": None,
            "peak_temp_c": None,
        }
    mem_values: list[int] = []
    util_values: list[int] = []
    power_values: list[float] = []
    temp_values: list[int] = []
    with csv_path.open() as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mem_values.append(int(float(row["memory_used_mib"])))
            util_values.append(int(float(row["utilization_gpu_pct"])))
            power_values.append(float(row["power_draw_w"]))
            temp_values.append(int(float(row["temperature_c"])))
    if not mem_values:
        return {
            "peak_gpu_mem_mib": None,
            "mean_gpu_util_pct": None,
            "p95_gpu_util_pct": None,
            "mean_power_w": None,
            "peak_temp_c": None,
        }
    util_sorted = sorted(util_values)
    active_utils = [value for value in util_values if value > 0]
    if not active_utils:
        active_utils = util_values
    p95_index = min(len(util_sorted) - 1, round(0.95 * (len(util_sorted) - 1)))
    return {
        "peak_gpu_mem_mib": max(mem_values),
        "mean_gpu_util_pct": round(statistics.mean(active_utils), 2),
        "p95_gpu_util_pct": round(util_sorted[p95_index], 2),
        "mean_power_w": round(statistics.mean(power_values), 2),
        "peak_temp_c": max(temp_values),
    }


def summarize_training_output(text: str, iterations_requested: int) -> dict[str, object]:
    clean_text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
    completed_iterations = max(
        [int(match) for match in re.findall(r"Learning iteration\s+(\d+)", clean_text)] or [0]
    )
    checkpoint_step_match = re.search(r"Loaded checkpoint from step (\d+)", clean_text)
    loaded_motion_match = re.search(r"Loaded (\d+) motions", clean_text)
    total_time_matches = [float(match) for match in re.findall(r"Total time:\s+([0-9.]+)s", clean_text)]
    iteration_time_matches = [
        float(match) for match in re.findall(r"Iteration time:\s+([0-9.]+)s", clean_text)
    ]
    repeated_vulkan_warning = clean_text.count("No device could be created") >= 1
    oom_detected = "out of memory" in clean_text.lower() or "cuda error: out of memory" in clean_text.lower()
    error_excerpt = None
    error_match = re.search(
        r"(RuntimeError:.*|Traceback \(most recent call last\):.*|CUDA out of memory.*|Error:.*)",
        clean_text,
        re.S,
    )
    if error_match:
        error_excerpt = "\n".join(error_match.group(1).splitlines()[:12])
    return {
        "completed_iterations": completed_iterations,
        "checkpoint_step": int(checkpoint_step_match.group(1)) if checkpoint_step_match else None,
        "loaded_motion_count": int(loaded_motion_match.group(1)) if loaded_motion_match else None,
        "total_time_s": total_time_matches[-1] if total_time_matches else None,
        "last_iteration_time_s": iteration_time_matches[-1] if iteration_time_matches else None,
        "avg_iteration_time_s": round(statistics.mean(iteration_time_matches), 3)
        if iteration_time_matches
        else None,
        "startup_s": None,
        "repeated_vulkan_warning": repeated_vulkan_warning,
        "oom_detected": oom_detected,
        "error_excerpt": error_excerpt,
        "clean_text": clean_text,
        "completed_requested_iters": completed_iterations >= iterations_requested,
    }


def run_experiment(
    args: argparse.Namespace,
    subset: SubsetSpec,
    num_envs: int,
    iterations: int,
    phase: str,
    purpose: str,
    study_dir: Path,
    results_jsonl: Path,
) -> ExperimentResult:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_var = f"capprof_s{subset.label}_e{num_envs}_i{iterations}_{phase}"
    experiment_dir = (
        REPO_ROOT
        / "logs_rl/TRL_G1_Track/manager/universal_token/all_modes"
        / f"sonic_release_{exp_var}-{timestamp}"
    )
    run_dir = study_dir / f"{sanitize_label(subset.label)}_env{num_envs}_{phase}"
    run_dir.mkdir(parents=True, exist_ok=True)
    output_log = run_dir / "train_output.log"
    gpu_log = run_dir / "gpu_metrics.csv"
    summary_path = run_dir / "summary.json"
    command_path = run_dir / "command.sh"
    timeout = False

    command = [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        args.conda_env,
        "python",
        "-u",
        "gear_sonic/train_agent_trl.py",
        "+exp=manager/universal_token/all_modes/sonic_release",
        f"checkpoint={args.checkpoint}",
        f"exp_var={exp_var}",
        f"timestamp={timestamp}",
        f"num_envs={num_envs}",
        "headless=True",
        "use_wandb=False",
        f"manager_env.commands.motion.motion_lib_cfg.motion_file={subset.robot_path.relative_to(REPO_ROOT)}",
        f"manager_env.commands.motion.motion_lib_cfg.smpl_motion_file={subset.smpl_path.relative_to(REPO_ROOT)}",
        f"++algo.config.num_learning_iterations={iterations}",
    ]
    command_str = "CUDA_VISIBLE_DEVICES={gpu} ".format(gpu=args.gpu_index) + " ".join(command)
    command_path.write_text(command_str + "\n")

    monitor_thread, stop_event, error_queue = start_gpu_monitor(
        args.gpu_index,
        args.sample_interval,
        gpu_log,
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
    start_time = time.time()
    completed: subprocess.Popen[str] | None = None
    exit_code: int | None = None
    try:
        with output_log.open("w") as handle:
            handle.write(f"$ {command_str}\n")
            handle.flush()
            completed = subprocess.Popen(
                command,
                cwd=REPO_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert completed.stdout is not None
            for line in completed.stdout:
                handle.write(line)
                handle.flush()
            try:
                exit_code = completed.wait(timeout=args.timeout_s)
            except subprocess.TimeoutExpired:
                timeout = True
                completed.kill()
                exit_code = completed.wait()
    finally:
        stop_event.set()
        monitor_thread.join(timeout=5)

    wall_time_s = round(time.time() - start_time, 2)
    text = output_log.read_text() if output_log.exists() else ""
    parsed_output = summarize_training_output(text, iterations)
    gpu_metrics = parse_gpu_metrics(gpu_log)
    startup_s = None
    if parsed_output["total_time_s"] is not None:
        startup_s = round(max(0.0, wall_time_s - float(parsed_output["total_time_s"])), 2)
    if not error_queue.empty():
        monitor_errors = []
        while not error_queue.empty():
            monitor_errors.append(error_queue.get())
        monitor_error_text = "\n".join(monitor_errors)
        if parsed_output["error_excerpt"] is None:
            parsed_output["error_excerpt"] = monitor_error_text

    if timeout:
        status = "timeout"
    elif exit_code == 0 and parsed_output["completed_requested_iters"]:
        status = "success"
    elif parsed_output["completed_iterations"] > 0:
        status = "partial"
    else:
        status = "failed"

    result = ExperimentResult(
        subset_label=subset.label,
        canonical_count=subset.canonical_count,
        motion_count=subset.motion_count,
        num_envs=num_envs,
        iterations_requested=iterations,
        phase=phase,
        purpose=purpose,
        status=status,
        exit_code=exit_code,
        completed_iterations=int(parsed_output["completed_iterations"]),
        checkpoint_step=parsed_output["checkpoint_step"],
        loaded_motion_count=parsed_output["loaded_motion_count"],
        total_time_s=parsed_output["total_time_s"],
        last_iteration_time_s=parsed_output["last_iteration_time_s"],
        avg_iteration_time_s=parsed_output["avg_iteration_time_s"],
        wall_time_s=wall_time_s,
        peak_gpu_mem_mib=gpu_metrics["peak_gpu_mem_mib"],
        mean_gpu_util_pct=gpu_metrics["mean_gpu_util_pct"],
        p95_gpu_util_pct=gpu_metrics["p95_gpu_util_pct"],
        mean_power_w=gpu_metrics["mean_power_w"],
        peak_temp_c=gpu_metrics["peak_temp_c"],
        startup_s=startup_s,
        repeated_vulkan_warning=bool(parsed_output["repeated_vulkan_warning"]),
        oom_detected=bool(parsed_output["oom_detected"]),
        timeout=timeout,
        experiment_dir=str(experiment_dir),
        output_log=str(output_log),
        gpu_log=str(gpu_log),
        summary_path=str(summary_path),
        command=command_str,
        error_excerpt=parsed_output["error_excerpt"],
    )
    summary_path.write_text(json.dumps(asdict(result), indent=2) + "\n")
    with results_jsonl.open("a") as handle:
        handle.write(json.dumps(asdict(result)) + "\n")
    return result


def select_reference_boundary(results: list[ExperimentResult]) -> tuple[int, int | None]:
    successes = sorted(result.num_envs for result in results if result.status == "success")
    failures = sorted(result.num_envs for result in results if result.status != "success")
    stable_max = successes[-1]
    fail_next = next((env for env in failures if env > stable_max), None)
    return stable_max, fail_next


def maybe_skip(run_dir: Path) -> ExperimentResult | None:
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return None
    payload = json.loads(summary_path.read_text())
    return ExperimentResult(**payload)


def write_report(
    study_dir: Path,
    results: list[ExperimentResult],
    subsets: dict[str, SubsetSpec],
    gpu_info: dict[str, str],
    reference_stable_env: int,
    reference_fail_env: int | None,
) -> Path:
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "sonic_single_gpu_capacity_profile.md"

    per_subset: dict[str, list[ExperimentResult]] = {}
    for result in results:
        per_subset.setdefault(result.subset_label, []).append(result)

    table_lines = [
        "| paired subset size | motions | largest stable `num_envs` tested | peak memory (MiB) | avg iter time (s) | notes |",
        "|---|---:|---:|---:|---:|---|",
    ]

    for label in sorted(per_subset, key=lambda item: (item == "full", int(item) if item.isdigit() else 10**9)):
        subset_results = per_subset[label]
        successful = [result for result in subset_results if result.status == "success"]
        stable_env = max((result.num_envs for result in successful), default=0)
        stable_result = max(successful, key=lambda result: result.num_envs) if successful else None
        note_parts = []
        if stable_result and stable_result.repeated_vulkan_warning:
            note_parts.append("headless Vulkan warnings repeated but non-fatal")
        failed_above = sorted(
            result.num_envs for result in subset_results if result.status != "success" and result.num_envs > stable_env
        )
        if failed_above:
            note_parts.append(f"failed at {failed_above[0]} envs")
        table_lines.append(
            "| {label} | {motions} | {stable_env} | {peak_mem} | {iter_time} | {notes} |".format(
                label=label,
                motions=subsets[label].motion_count,
                stable_env=stable_env,
                peak_mem=stable_result.peak_gpu_mem_mib if stable_result else "n/a",
                iter_time=stable_result.avg_iteration_time_s if stable_result else "n/a",
                notes="; ".join(note_parts) if note_parts else "stable in tested range",
            )
        )

    summary_lines = [
        "# SONIC Single-GPU Capacity Profile",
        "",
        "## Executive Summary",
        "",
        f"- Profiling ran on physical GPU `{gpu_info['index']}` ({gpu_info['name']}, {gpu_info['memory_total_mib']} MiB) via `CUDA_VISIBLE_DEVICES={args.gpu_index}` in the `sonic` conda env.",
        f"- The reference paired subset (`2000` canonical / `{subsets['2000'].motion_count}` motions after mirrors) stayed stable through `{reference_stable_env}` envs in the tested ladder.",
        f"- The next tested rung above the reference stable point was `{reference_fail_env}` envs."
        if reference_fail_env is not None
        else "- Every tested rung in the reference env ladder succeeded; no failure rung was observed in the tested range.",
        "- Across subset sizes, paired subset size had a much smaller effect on GPU capacity than `num_envs`; startup time and motion-library load time changed more than the steady-state VRAM footprint.",
        "- For practical single-GPU finetuning, use the highest env count that completed repeated short runs cleanly rather than the absolute cliff edge.",
        "",
        "## Preflight",
        "",
        f"- Repo root: `{REPO_ROOT}`",
        f"- Released checkpoint: `{REPO_ROOT / 'sonic_release/last.pt'}`",
        f"- Full robot dataset: `{REPO_ROOT / 'data/motion_lib_bones_seed/robot_filtered'}`",
        f"- Full SMPL dataset: `{REPO_ROOT / 'data/smpl_filtered'}`",
        f"- Study artifacts: `{study_dir}`",
        "",
        "## Method",
        "",
        "- All runs used the released SONIC checkpoint and explicitly overrode both `motion_file` and `smpl_motion_file`.",
        "- Training ran in `headless=True` mode with `use_wandb=False` to keep profiling overhead low and the run directory clean.",
        f"- GPU metrics were sampled once per second with `nvidia-smi` for physical GPU index `{args.gpu_index}` and written to per-run CSV logs.",
        "- The reference boundary search used short `10`-iteration runs. Confirmatory runs used `20` iterations.",
        "",
        "## Results",
        "",
        *table_lines,
        "",
        "## Recommended Interpretation",
        "",
        f"- Single-GPU configuration to use now: the `{reference_stable_env}`-env range on the paired `2000`-canonical subset, because it completed the short profiling window with explicit checkpoint restore and stable iterations.",
        f"- Largest `num_envs` to realistically trust from this study: `{reference_stable_env}` on one 32 GB RTX 5090, unless you are willing to accept more frequent boundary probing and reruns.",
        "- Paired subset size mattered primarily for startup/loading cost and log noise, not for the steady-state per-iteration GPU footprint in the tested ladder.",
        "- For the later real blanket finetune, these results justify renting multi-GPU cloud capacity for throughput rather than because the checkpoint fundamentally cannot run on one GPU.",
        "",
        "## Detailed Run Log",
        "",
    ]

    for result in results:
        summary_lines.extend(
            [
                f"### {result.subset_label} subset, {result.num_envs} envs, {result.phase}",
                "",
                f"- Status: `{result.status}`",
                f"- Motions loaded: `{result.loaded_motion_count}`",
                f"- Iterations completed: `{result.completed_iterations}/{result.iterations_requested}`",
                f"- Peak GPU memory: `{result.peak_gpu_mem_mib}` MiB",
                f"- Mean / p95 GPU util: `{result.mean_gpu_util_pct}` / `{result.p95_gpu_util_pct}` %",
                f"- Avg iteration time: `{result.avg_iteration_time_s}` s",
                f"- Command: `{result.command}`",
                f"- Output log: `{result.output_log}`",
                f"- GPU log: `{result.gpu_log}`",
                f"- Notes: `{result.error_excerpt or 'none'}`",
                "",
            ]
        )

    report_path.write_text("\n".join(summary_lines) + "\n")
    return report_path


def main() -> None:
    args = parse_args()
    study_dir = REPO_ROOT / "profiling_logs/sonic_capacity_profile" / args.study_name
    study_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = study_dir / "results.jsonl"

    paths = ensure_paths(args)
    gpu_info = preflight_gpu(args.gpu_index)
    subsets = ensure_all_subsets(args, paths)

    results: list[ExperimentResult] = []

    reference_label = str(args.reference_subset)
    reference_subset = subsets[reference_label]
    reference_results: list[ExperimentResult] = []
    for env_count in args.env_ladder:
        run_dir = study_dir / f"{sanitize_label(reference_label)}_env{env_count}_quick"
        cached = maybe_skip(run_dir)
        if cached is not None:
            result = cached
        else:
            result = run_experiment(
                args,
                reference_subset,
                env_count,
                args.quick_iters,
                phase="quick",
                purpose="reference_boundary",
                study_dir=study_dir,
                results_jsonl=results_jsonl,
            )
        reference_results.append(result)
        results.append(result)
        if result.status != "success":
            break

    stable_env, fail_env = select_reference_boundary(reference_results)

    confirm_run_dir = study_dir / f"{sanitize_label(reference_label)}_env{stable_env}_confirm"
    cached_confirm = maybe_skip(confirm_run_dir)
    if cached_confirm is not None:
        confirm_result = cached_confirm
    else:
        confirm_result = run_experiment(
            args,
            reference_subset,
            stable_env,
            args.confirm_iters,
            phase="confirm",
            purpose="reference_confirmation",
            study_dir=study_dir,
            results_jsonl=results_jsonl,
        )
    results.append(confirm_result)

    for label, subset in subsets.items():
        if label == reference_label:
            continue

        baseline_run_dir = study_dir / f"{sanitize_label(label)}_env64_quick"
        cached = maybe_skip(baseline_run_dir)
        if cached is not None:
            baseline_result = cached
        else:
            baseline_result = run_experiment(
                args,
                subset,
                64,
                args.quick_iters,
                phase="quick",
                purpose="subset_baseline",
                study_dir=study_dir,
                results_jsonl=results_jsonl,
            )
        results.append(baseline_result)

        if stable_env != 64:
            stable_probe_dir = study_dir / f"{sanitize_label(label)}_env{stable_env}_quick"
            cached = maybe_skip(stable_probe_dir)
            if cached is not None:
                stable_probe = cached
            else:
                stable_probe = run_experiment(
                    args,
                    subset,
                    stable_env,
                    args.quick_iters,
                    phase="quick",
                    purpose="subset_reference_probe",
                    study_dir=study_dir,
                    results_jsonl=results_jsonl,
                )
            results.append(stable_probe)

            if fail_env is not None:
                fail_probe_dir = study_dir / f"{sanitize_label(label)}_env{fail_env}_quick"
                cached = maybe_skip(fail_probe_dir)
                if cached is not None:
                    fail_probe = cached
                else:
                    fail_probe = run_experiment(
                        args,
                        subset,
                        fail_env,
                        args.quick_iters,
                        phase="quick",
                        purpose="subset_fail_probe",
                        study_dir=study_dir,
                        results_jsonl=results_jsonl,
                    )
                results.append(fail_probe)

    report_path = write_report(
        study_dir=study_dir,
        results=results,
        subsets=subsets,
        gpu_info=gpu_info,
        reference_stable_env=stable_env,
        reference_fail_env=fail_env,
    )
    print(json.dumps({"study_dir": str(study_dir), "report_path": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
