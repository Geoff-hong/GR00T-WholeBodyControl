#!/usr/bin/env python3
"""Build a matched robot+SMPL SONIC subset using symlinks."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-root", type=Path, required=True, help="Original robot dataset root")
    parser.add_argument("--smpl-root", type=Path, required=True, help="Original SMPL dataset root")
    parser.add_argument("--output-root", type=Path, required=True, help="Subset output root")
    parser.add_argument(
        "--num-canonical",
        type=int,
        default=2000,
        help="Number of canonical non-mirrored motions to sample",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for sampling")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete an existing output root before creating the subset",
    )
    return parser.parse_args()


def validate_root(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{label} does not exist or is not a directory: {path}")
    return path


def build_index(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    duplicates: list[str] = []
    for file_path in sorted(root.rglob("*.pkl")):
        if file_path.name == "metadata.pkl":
            continue
        stem = file_path.stem
        if stem in index:
            duplicates.append(stem)
            continue
        index[stem] = file_path
    if duplicates:
        sample = ", ".join(sorted(duplicates)[:10])
        raise RuntimeError(f"Duplicate motion stems found under {root}: {sample}")
    return index


def safe_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return
        raise FileExistsError(f"Refusing to overwrite existing path: {dst}")
    dst.symlink_to(src)


def main() -> None:
    args = parse_args()

    robot_root = validate_root(args.robot_root, "Robot root")
    smpl_root = validate_root(args.smpl_root, "SMPL root")
    output_root = args.output_root.resolve()

    if output_root.exists():
        if not args.force:
            raise FileExistsError(
                f"Output root already exists: {output_root}. Re-run with --force to rebuild it."
            )
        shutil.rmtree(output_root)

    robot_index = build_index(robot_root)
    smpl_index = build_index(smpl_root)

    canonical_candidates = sorted(
        stem for stem in robot_index if not stem.endswith("_M") and stem in smpl_index
    )
    if args.num_canonical > len(canonical_candidates):
        raise ValueError(
            f"Requested {args.num_canonical} canonical motions, but only "
            f"{len(canonical_candidates)} matched canonical motions are available."
        )

    rng = random.Random(args.seed)
    sampled_canonical = sorted(rng.sample(canonical_candidates, args.num_canonical))

    robot_subset_root = output_root / "robot_filtered"
    smpl_subset_root = output_root / "smpl_filtered"

    included_stems: list[str] = []
    skipped_variants: list[dict[str, object]] = []
    linked_robot_subdirs: Counter[str] = Counter()
    mirror_absent_on_both: list[str] = []

    for canonical_stem in sampled_canonical:
        variants = (canonical_stem, f"{canonical_stem}_M")
        for variant_index, stem in enumerate(variants):
            robot_path = robot_index.get(stem)
            smpl_path = smpl_index.get(stem)

            if robot_path is None and smpl_path is None:
                if variant_index == 1:
                    mirror_absent_on_both.append(stem)
                continue
            if robot_path is None or smpl_path is None:
                skipped_variants.append(
                    {
                        "stem": stem,
                        "missing_robot": robot_path is None,
                        "missing_smpl": smpl_path is None,
                    }
                )
                continue

            robot_rel = robot_path.relative_to(robot_root)
            smpl_rel = smpl_path.relative_to(smpl_root)
            safe_symlink(robot_path.resolve(), robot_subset_root / robot_rel)
            safe_symlink(smpl_path.resolve(), smpl_subset_root / smpl_rel)

            included_stems.append(stem)
            linked_robot_subdirs[str(robot_rel.parent)] += 1

    included_mirrors = sorted(stem for stem in included_stems if stem.endswith("_M"))
    included_canonical = sorted(stem for stem in included_stems if not stem.endswith("_M"))

    manifest = {
        "robot_root": str(robot_root),
        "smpl_root": str(smpl_root),
        "output_root": str(output_root),
        "seed": args.seed,
        "requested_num_canonical": args.num_canonical,
        "available_matched_canonical": len(canonical_candidates),
        "selected_canonical": len(sampled_canonical),
        "included_pairs": len(included_stems),
        "included_canonical_count": len(included_canonical),
        "included_mirror_count": len(included_mirrors),
        "mirror_absent_on_both_count": len(mirror_absent_on_both),
        "mirror_absent_on_both": mirror_absent_on_both,
        "robot_links": sum(1 for _ in robot_subset_root.rglob("*.pkl")),
        "smpl_links": sum(1 for _ in smpl_subset_root.rglob("*.pkl")),
        "skipped_variant_count": len(skipped_variants),
        "skipped_variants": skipped_variants,
        "sampled_canonical_stems": sampled_canonical,
        "robot_subdir_distribution": dict(linked_robot_subdirs.most_common()),
    }

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "subset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    summary = {
        "output_root": manifest["output_root"],
        "selected_canonical": manifest["selected_canonical"],
        "included_canonical_count": manifest["included_canonical_count"],
        "included_mirror_count": manifest["included_mirror_count"],
        "mirror_absent_on_both_count": manifest["mirror_absent_on_both_count"],
        "skipped_variant_count": manifest["skipped_variant_count"],
        "robot_links": manifest["robot_links"],
        "smpl_links": manifest["smpl_links"],
        "manifest_path": str(output_root / "subset_manifest.json"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
