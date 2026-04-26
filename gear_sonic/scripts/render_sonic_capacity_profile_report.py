#!/usr/bin/env python3
"""Render a combined SONIC single-GPU capacity report from completed studies."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STUDY_ROOT = REPO_ROOT / "profiling_logs" / "sonic_capacity_profile"
DEFAULT_REPORT_PATH = REPO_ROOT / "reports" / "sonic_single_gpu_capacity_profile.md"
DEFAULT_REFERENCE_SUBSET = "2000"
DEFAULT_STUDY_NAMES = [
    "sonic_capacity_profile_main",
    "sonic_capacity_profile_high_env",
    "sonic_capacity_profile_boundary",
]


@dataclass(frozen=True)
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
    study_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=DEFAULT_STUDY_ROOT)
    parser.add_argument("--study-names", nargs="+", default=DEFAULT_STUDY_NAMES)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--gpu-index", type=int, default=4)
    parser.add_argument("--reference-subset", default=DEFAULT_REFERENCE_SUBSET)
    return parser.parse_args()


def label_sort_key(label: str) -> tuple[int, int]:
    if label == "full":
        return (1, 10**12)
    if label.isdigit():
        return (0, int(label))
    return (0, 10**11)


def status_rank(status: str) -> int:
    return {
        "success": 3,
        "partial": 2,
        "timeout": 1,
        "failed": 0,
    }.get(status, -1)


def phase_rank(phase: str) -> int:
    return {
        "confirm": 1,
        "quick": 0,
    }.get(phase, -1)


def fmt_number(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text if text else "0"


def fmt_notes(parts: list[str]) -> str:
    cleaned = [part for part in parts if part]
    return "; ".join(cleaned) if cleaned else "none"


def query_gpu(gpu_index: int) -> dict[str, str]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used",
        "--format=csv,noheader,nounits",
        "-i",
        str(gpu_index),
    ]
    completed = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if completed.returncode != 0 or not completed.stdout.strip():
        return {
            "index": str(gpu_index),
            "name": "unknown",
            "memory_total_mib": "unknown",
            "memory_used_mib": "unknown",
        }
    parts = [field.strip() for field in completed.stdout.strip().split(",")]
    return {
        "index": parts[0],
        "name": parts[1],
        "memory_total_mib": parts[2],
        "memory_used_mib": parts[3],
    }


def load_results(study_root: Path, study_names: list[str]) -> tuple[list[ExperimentResult], list[Path]]:
    results: list[ExperimentResult] = []
    study_dirs: list[Path] = []
    for study_name in study_names:
        study_dir = study_root / study_name
        results_path = study_dir / "results.jsonl"
        if not results_path.is_file():
            raise FileNotFoundError(f"Missing results file: {results_path}")
        study_dirs.append(study_dir)
        for line in results_path.read_text().splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            payload["study_name"] = study_name
            results.append(ExperimentResult(**payload))
    return results, study_dirs


def group_by_subset(results: list[ExperimentResult]) -> dict[str, list[ExperimentResult]]:
    grouped: dict[str, list[ExperimentResult]] = {}
    for result in results:
        grouped.setdefault(result.subset_label, []).append(result)
    return grouped


def build_subset_metadata(results: list[ExperimentResult]) -> dict[str, dict[str, int | None]]:
    subset_meta: dict[str, dict[str, int | None]] = {}
    for result in results:
        subset_meta.setdefault(
            result.subset_label,
            {
                "canonical_count": result.canonical_count,
                "motion_count": result.motion_count,
            },
        )
    return subset_meta


def pick_preferred(results: list[ExperimentResult]) -> ExperimentResult:
    if not results:
        raise ValueError("pick_preferred() requires at least one result")
    return max(
        results,
        key=lambda result: (
            status_rank(result.status),
            phase_rank(result.phase),
            result.completed_iterations,
            result.iterations_requested,
            result.num_envs,
            1 if not result.oom_detected else 0,
            1 if not result.timeout else 0,
            result.wall_time_s,
        ),
    )


def select_result(
    grouped: dict[str, list[ExperimentResult]],
    subset_label: str,
    num_envs: int,
) -> ExperimentResult | None:
    matches = [
        result
        for result in grouped.get(subset_label, [])
        if result.num_envs == num_envs
    ]
    return pick_preferred(matches) if matches else None


def highest_success(grouped: dict[str, list[ExperimentResult]], subset_label: str) -> ExperimentResult | None:
    successes = [
        result
        for result in grouped.get(subset_label, [])
        if result.status == "success"
    ]
    if not successes:
        return None
    highest_env = max(result.num_envs for result in successes)
    return pick_preferred([result for result in successes if result.num_envs == highest_env])


def first_failure_above(
    grouped: dict[str, list[ExperimentResult]],
    subset_label: str,
    stable_env: int,
) -> ExperimentResult | None:
    failures = [
        result
        for result in grouped.get(subset_label, [])
        if result.status != "success" and result.num_envs > stable_env
    ]
    if not failures:
        return None
    first_env = min(result.num_envs for result in failures)
    return pick_preferred([result for result in failures if result.num_envs == first_env])


def choose_reference_rows(grouped: dict[str, list[ExperimentResult]], reference_subset: str) -> list[ExperimentResult]:
    reference_success = highest_success(grouped, reference_subset)
    stable_env = reference_success.num_envs if reference_success else 0
    failure = first_failure_above(grouped, reference_subset, stable_env)
    selected_envs = [64, 1024, 4096, 8192]
    if stable_env:
        selected_envs.append(stable_env)
    if failure is not None:
        selected_envs.append(failure.num_envs)

    rows: list[ExperimentResult] = []
    seen_envs: set[int] = set()
    for env_count in selected_envs:
        if env_count in seen_envs:
            continue
        result = select_result(grouped, reference_subset, env_count)
        if result is None:
            continue
        rows.append(result)
        seen_envs.add(env_count)
    return rows


def build_report_lines(
    results: list[ExperimentResult],
    study_dirs: list[Path],
    gpu_info: dict[str, str],
    reference_subset: str,
    study_root: Path,
    report_path: Path,
    gpu_index: int,
) -> list[str]:
    grouped = group_by_subset(results)
    subset_meta = build_subset_metadata(results)
    ordered_labels = sorted(grouped, key=label_sort_key)

    reference_success = highest_success(grouped, reference_subset)
    if reference_success is None:
        raise RuntimeError(f"No successful runs found for reference subset {reference_subset}")
    reference_fail = first_failure_above(grouped, reference_subset, reference_success.num_envs)

    full_success = highest_success(grouped, "full")
    recommended_env = 8192 if full_success and full_success.num_envs >= 8192 else reference_success.num_envs
    recommended_result = select_result(grouped, reference_subset, recommended_env) or reference_success

    gpu_total_mib = None
    try:
        gpu_total_mib = int(gpu_info["memory_total_mib"])
    except (KeyError, TypeError, ValueError):
        gpu_total_mib = None

    edge_headroom = (
        gpu_total_mib - reference_success.peak_gpu_mem_mib
        if gpu_total_mib is not None and reference_success.peak_gpu_mem_mib is not None
        else None
    )
    recommended_headroom = (
        gpu_total_mib - recommended_result.peak_gpu_mem_mib
        if gpu_total_mib is not None and recommended_result.peak_gpu_mem_mib is not None
        else None
    )

    lines = [
        "# SONIC Single-GPU Capacity Profile",
        "",
        "## Executive Summary",
        "",
        (
            f"- Profiling ran on physical GPU `{gpu_info['index']}` "
            f"({gpu_info['name']}, {gpu_info['memory_total_mib']} MiB total) "
            f"via `CUDA_VISIBLE_DEVICES={gpu_index}` in the `sonic` conda env."
        ),
        (
            f"- Maximum empirically confirmed stable setting on the paired `{reference_subset}`-canonical subset: "
            f"`{reference_success.num_envs}` envs for `{reference_success.iterations_requested}` iterations, "
            f"`{fmt_number(reference_success.peak_gpu_mem_mib)}` MiB peak GPU memory, "
            f"`{fmt_number(reference_success.avg_iteration_time_s)}` s average iteration time."
        ),
        (
            f"- First failure above that boundary: `{reference_fail.num_envs}` envs "
            f"({reference_fail.status}, `{reference_fail.completed_iterations}/{reference_fail.iterations_requested}` iterations) "
            "with an OOM path in the forward pass."
            if reference_fail is not None
            else "- No failing rung was observed above the reference stable point in the tested range."
        ),
        (
            f"- Full paired dataset feasibility is confirmed: `full` "
            f"(`{subset_meta['full']['canonical_count']}` canonical / `{subset_meta['full']['motion_count']}` motions) "
            f"ran successfully at `{full_success.num_envs}` envs with "
            f"`{fmt_number(full_success.peak_gpu_mem_mib)}` MiB peak and "
            f"`{fmt_number(full_success.startup_s)}` s startup."
            if full_success is not None
            else "- The full paired dataset was not part of the loaded studies."
        ),
        (
            f"- Recommended single-GPU default for real continued finetuning: `{recommended_env}` envs. "
            f"It keeps more margin than the `{reference_success.num_envs}`-env cliff edge "
            f"({fmt_number(recommended_headroom)} MiB vs {fmt_number(edge_headroom)} MiB headroom on this 32 GB card)."
            if recommended_env != reference_success.num_envs and recommended_headroom is not None and edge_headroom is not None
            else f"- Recommended single-GPU default for real continued finetuning: `{recommended_env}` envs."
        ),
        "",
        "## Study Inventory",
        "",
        "| study | scope | runs | artifacts |",
        "|---|---|---:|---|",
    ]

    scope_labels = {
        "sonic_capacity_profile_main": "Reference ramp `64-1024` plus subset-size sweep",
        "sonic_capacity_profile_high_env": "Reference ramp `1536-8192` plus large-subset/full checks",
        "sonic_capacity_profile_boundary": "Boundary bracket `8192-9728` plus confirm at `9216`",
    }
    for study_dir in study_dirs:
        study_name = study_dir.name
        run_count = sum(1 for result in results if result.study_name == study_name)
        lines.append(
            f"| `{study_name}` | {scope_labels.get(study_name, 'Completed profiling study')} | "
            f"{run_count} | `{study_dir}` |"
        )

    lines.extend(
        [
            "",
            "## Reference Boundary",
            "",
            f"Paired subset `{reference_subset}` corresponds to "
            f"`{subset_meta[reference_subset]['canonical_count']}` canonical motions and "
            f"`{subset_meta[reference_subset]['motion_count']}` paired robot+SMPL motions after mirrors.",
            "",
            "| envs | phase | status | peak MiB | avg iter s | startup s | notes |",
            "|---:|---|---|---:|---:|---:|---|",
        ]
    )

    for result in choose_reference_rows(grouped, reference_subset):
        notes = []
        if result.repeated_vulkan_warning:
            notes.append("headless Vulkan warning, non-fatal")
        if result.oom_detected:
            notes.append("OOM detected")
        if result.phase == "confirm":
            notes.append("confirmation run")
        if result.status != "success" and result.error_excerpt:
            notes.append("forward pass failed")
        lines.append(
            f"| {result.num_envs} | `{result.phase}` | `{result.status}` | "
            f"{fmt_number(result.peak_gpu_mem_mib)} | {fmt_number(result.avg_iteration_time_s)} | "
            f"{fmt_number(result.startup_s)} | {fmt_notes(notes)} |"
        )

    lines.extend(
        [
            "",
            "## Cross-Subset Comparison",
            "",
            "| subset | canonical | motions | startup @64 s | highest stable env tested | peak MiB at highest stable | avg iter s at highest stable | notes |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for label in ordered_labels:
        highest = highest_success(grouped, label)
        baseline = select_result(grouped, label, 64)
        notes = []
        if label == "full":
            notes.append("full paired dataset")
        if highest is None:
            continue
        if highest.num_envs < reference_success.num_envs:
            notes.append(f"profiled only through {highest.num_envs} envs")
        if highest.repeated_vulkan_warning:
            notes.append("headless Vulkan warning, non-fatal")
        lines.append(
            f"| `{label}` | {fmt_number(subset_meta[label]['canonical_count'])} | "
            f"{fmt_number(subset_meta[label]['motion_count'])} | "
            f"{fmt_number(baseline.startup_s if baseline else None)} | {highest.num_envs} | "
            f"{fmt_number(highest.peak_gpu_mem_mib)} | {fmt_number(highest.avg_iteration_time_s)} | "
            f"{fmt_notes(notes)} |"
        )

    large_subset_labels = [label for label in ["2000", "8000", "full"] if label in grouped]
    if large_subset_labels:
        lines.extend(
            [
                "",
                "## Large-Subset 8192-Env Check",
                "",
                "| subset | motions | status at 8192 | peak MiB | avg iter s | startup s |",
                "|---|---:|---|---:|---:|---:|",
            ]
        )
        for label in large_subset_labels:
            result = select_result(grouped, label, 8192)
            if result is None:
                continue
            lines.append(
                f"| `{label}` | {fmt_number(subset_meta[label]['motion_count'])} | `{result.status}` | "
                f"{fmt_number(result.peak_gpu_mem_mib)} | {fmt_number(result.avg_iteration_time_s)} | "
                f"{fmt_number(result.startup_s)} |"
            )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                f"- Absolute edge: `{reference_success.num_envs}` envs is now confirmed on the reference subset, "
                f"but it leaves only about `{fmt_number(edge_headroom)}` MiB of observed VRAM headroom and the next rung "
                f"(`{reference_fail.num_envs}`) already fails."
                if reference_fail is not None and edge_headroom is not None
                else f"- Absolute edge: `{reference_success.num_envs}` envs is the highest confirmed stable setting in the loaded studies."
            ),
            (
                f"- Practical default: `{recommended_env}` envs is the best single-GPU starting point for continued finetuning. "
                f"It already works on the full paired dataset and avoids running directly on the `9216 -> 9728` cliff."
                if full_success is not None and recommended_env == 8192
                else f"- Practical default: start from `{recommended_env}` envs and move upward only if you need to probe the boundary again."
            ),
            "- Dataset size effect: subset size changed startup time dramatically, but changed steady-state capacity much less. The `full` dataset needed roughly 164 to 218 seconds of startup in these runs, while smaller subsets were usually ready in roughly 27 to 47 seconds at 64 envs.",
            "- Workflow guidance: use `1024-2048` envs for short debug loops, `8192` envs for serious single-GPU throughput, and reserve `9216` for boundary benchmarking rather than day-to-day training.",
            "- Cloud recommendation: one RTX 5090 is sufficient for local adaptation experiments and even full paired-data finetuning. Rent multi-GPU cloud primarily for wall-clock throughput, larger blanket-data runs, or parallel experiments, not because SONIC cannot fit on one 32 GB GPU.",
            "",
            "## Artifacts",
            "",
            f"- Combined report renderer: `{Path(__file__).resolve()}`",
            f"- Raw study root: `{study_root}`",
            f"- Output report: `{report_path}`",
            "- Each study directory contains per-run `summary.json`, `train_output.log`, `gpu_metrics.csv`, and an aggregated `results.jsonl`.",
        ]
    )
    return lines


def main() -> None:
    args = parse_args()
    results, study_dirs = load_results(args.study_root, args.study_names)
    gpu_info = query_gpu(args.gpu_index)
    report_lines = build_report_lines(
        results=results,
        study_dirs=study_dirs,
        gpu_info=gpu_info,
        reference_subset=args.reference_subset,
        study_root=args.study_root,
        report_path=args.report_path,
        gpu_index=args.gpu_index,
    )

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(report_lines) + "\n")
    print(
        json.dumps(
            {
                "report_path": str(args.report_path),
                "study_names": args.study_names,
                "study_root": str(args.study_root),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
