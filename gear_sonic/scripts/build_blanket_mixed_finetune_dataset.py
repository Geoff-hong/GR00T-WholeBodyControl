#!/usr/bin/env python3
"""Build mixed original+blanket finetuning datasets with sampling metadata."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-robot-root", type=Path, required=True)
    parser.add_argument("--original-smpl-root", type=Path, required=True)
    parser.add_argument("--blanket-robot-root", type=Path, required=True)
    parser.add_argument("--blanket-smpl-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--original-canonical-fraction", type=float, default=1.0)
    parser.add_argument("--original-num-canonical", type=int, default=None)
    parser.add_argument("--blanket-target-ratio", type=float, default=0.3)
    parser.add_argument("--blanket-prefix", default="blanket__")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def validate_dir(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{label} is not a directory: {path}")
    return path


def build_index(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    duplicates = []
    for path in sorted(root.rglob("*.pkl")):
        if path.name == "metadata.pkl":
            continue
        stem = path.stem
        if stem in index:
            duplicates.append(stem)
            continue
        index[stem] = path
    if duplicates:
        sample = ", ".join(sorted(duplicates)[:10])
        raise RuntimeError(f"Duplicate stems under {root}: {sample}")
    return index


def safe_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return
        raise FileExistsError(f"Refusing to overwrite {dst}")
    dst.symlink_to(src.resolve())


def select_original_stems(
    robot_index: dict[str, Path],
    smpl_index: dict[str, Path],
    canonical_fraction: float,
    num_canonical: int | None,
    seed: int,
) -> list[str]:
    matched = sorted(stem for stem in robot_index if stem in smpl_index)
    canonical = sorted(stem for stem in matched if not stem.endswith("_M"))
    if num_canonical is None:
        if not (0 < canonical_fraction <= 1.0):
            raise ValueError("--original-canonical-fraction must be in (0, 1]")
        num_canonical = math.ceil(len(canonical) * canonical_fraction)
    if num_canonical > len(canonical):
        raise ValueError(
            f"Requested {num_canonical} canonical motions, only {len(canonical)} available"
        )
    rng = random.Random(seed)
    selected_canonical = set(canonical if num_canonical == len(canonical) else rng.sample(canonical, num_canonical))
    selected = []
    for stem in matched:
        base = stem[:-2] if stem.endswith("_M") else stem
        if base in selected_canonical:
            selected.append(stem)
    return sorted(selected)


def main() -> None:
    args = parse_args()
    original_robot = validate_dir(args.original_robot_root, "original robot root")
    original_smpl = validate_dir(args.original_smpl_root, "original SMPL root")
    blanket_robot = validate_dir(args.blanket_robot_root, "blanket robot root")
    blanket_smpl = validate_dir(args.blanket_smpl_root, "blanket SMPL root")
    output_root = args.output_root.resolve()

    if output_root.exists():
        if not args.force:
            raise FileExistsError(f"{output_root} exists; pass --force to rebuild")
        shutil.rmtree(output_root)

    original_robot_index = build_index(original_robot)
    original_smpl_index = build_index(original_smpl)
    blanket_robot_index = build_index(blanket_robot)
    blanket_smpl_index = build_index(blanket_smpl)

    original_stems = select_original_stems(
        original_robot_index,
        original_smpl_index,
        args.original_canonical_fraction,
        args.original_num_canonical,
        args.seed,
    )
    blanket_stems = sorted(stem for stem in blanket_robot_index if stem in blanket_smpl_index)
    if not blanket_stems:
        raise RuntimeError("No matched blanket robot/SMPL stems found")

    robot_out = output_root / "robot_filtered"
    smpl_out = output_root / "smpl_filtered"

    for stem in original_stems:
        safe_symlink(original_robot_index[stem], robot_out / f"{stem}.pkl")
        safe_symlink(original_smpl_index[stem], smpl_out / f"{stem}.pkl")

    blanket_keys = []
    for stem in blanket_stems:
        mixed_key = f"{args.blanket_prefix}{stem}"
        blanket_keys.append(mixed_key)
        safe_symlink(blanket_robot_index[stem], robot_out / f"{mixed_key}.pkl")
        safe_symlink(blanket_smpl_index[stem], smpl_out / f"{mixed_key}.pkl")

    ratio = float(args.blanket_target_ratio)
    if not (0.0 < ratio < 1.0):
        raise ValueError("--blanket-target-ratio must be in (0, 1)")
    blanket_weight = ratio * len(original_stems) / ((1.0 - ratio) * len(blanket_keys))
    weight_by_motion = {key: blanket_weight for key in blanket_keys}

    sampling_metadata = {
        "motion_sampling": {
            "default_weight": 1.0,
            "weight_by_motion": weight_by_motion,
            "blanket_target_ratio": ratio,
            "blanket_weight": blanket_weight,
            "expected_blanket_probability": ratio,
        },
        "domains": {
            "original_count": len(original_stems),
            "blanket_count": len(blanket_keys),
            "blanket_prefix": args.blanket_prefix,
        },
    }
    (robot_out / "motion_sampling_weights.json").write_text(
        json.dumps(sampling_metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    smpl_metadata = {
        "smpl_y_up_by_motion": {key: False for key in blanket_keys},
        "notes": [
            "Original SONIC SMPL motions use the release config default smpl_y_up=true.",
            "Blanket snapshot SMPL motions are already runtime Z-up and must skip conversion.",
        ],
    }
    (smpl_out / "dataset_metadata.json").write_text(
        json.dumps(smpl_metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "output_root": str(output_root),
        "seed": args.seed,
        "original_robot_root": str(original_robot),
        "original_smpl_root": str(original_smpl),
        "blanket_robot_root": str(blanket_robot),
        "blanket_smpl_root": str(blanket_smpl),
        "original_canonical_fraction": args.original_canonical_fraction,
        "original_num_canonical": args.original_num_canonical,
        "original_count": len(original_stems),
        "blanket_count": len(blanket_keys),
        "total_count": len(original_stems) + len(blanket_keys),
        "blanket_target_ratio": ratio,
        "blanket_weight": blanket_weight,
        "sampling_weights_path": str(robot_out / "motion_sampling_weights.json"),
        "smpl_metadata_path": str(smpl_out / "dataset_metadata.json"),
        "original_stems": original_stems,
        "blanket_source_stems": blanket_stems,
        "blanket_mixed_keys": blanket_keys,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "mixed_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(
        json.dumps(
            {
                "output_root": str(output_root),
                "original_count": len(original_stems),
                "blanket_count": len(blanket_keys),
                "total_count": len(original_stems) + len(blanket_keys),
                "blanket_weight": blanket_weight,
                "expected_blanket_probability": ratio,
                "manifest": str(output_root / "mixed_manifest.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
