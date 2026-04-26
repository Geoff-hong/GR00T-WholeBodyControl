"""Compatibility shim for the subset of ``smpl_sim`` used by SONIC eval.

This checkout imports ``smpl_sim.smpllib.smpl_eval.compute_metrics_lite`` when
writing imitation-eval metrics, but the external ``smpl_sim`` package is not
vendored in this repo.  For local blanket finetune preparation we only need the
position-based MPJPE metrics consumed by ``ImEvalCallback``.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def _as_numpy_sequence(sequences: Iterable[np.ndarray]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for seq in sequences:
        arr = np.asarray(seq, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"Expected [T, J, 3] positions, got shape {arr.shape}")
        out.append(arr)
    return out


def compute_metrics_lite(
    pred_pos_all: Iterable[np.ndarray],
    gt_pos_all: Iterable[np.ndarray],
    concatenate: bool = False,
):
    """Compute the MPJPE metrics used by SONIC's imitation eval callback.

    Returns per-sequence arrays so the caller can do its own micro-averaging.
    ``mpjpe_g`` is computed in global coordinates, and ``mpjpe_l`` is computed
    after removing the root joint (joint 0) translation on each frame.
    """

    pred_seq = _as_numpy_sequence(pred_pos_all)
    gt_seq = _as_numpy_sequence(gt_pos_all)
    if len(pred_seq) != len(gt_seq):
        raise ValueError(f"Prediction/target sequence count mismatch: {len(pred_seq)} vs {len(gt_seq)}")

    mpjpe_g = []
    mpjpe_l = []
    for pred, gt in zip(pred_seq, gt_seq, strict=True):
        if pred.shape != gt.shape:
            raise ValueError(f"Prediction/target shape mismatch: {pred.shape} vs {gt.shape}")

        err_global = np.linalg.norm(pred - gt, axis=-1)

        pred_local = pred - pred[:, :1, :]
        gt_local = gt - gt[:, :1, :]
        err_local = np.linalg.norm(pred_local - gt_local, axis=-1)

        mpjpe_g.append(err_global.astype(np.float32, copy=False))
        mpjpe_l.append(err_local.astype(np.float32, copy=False))

    if concatenate:
        return {
            "mpjpe_g": np.concatenate(mpjpe_g, axis=0) if mpjpe_g else np.zeros((0, 0), dtype=np.float32),
            "mpjpe_l": np.concatenate(mpjpe_l, axis=0) if mpjpe_l else np.zeros((0, 0), dtype=np.float32),
        }

    return {"mpjpe_g": mpjpe_g, "mpjpe_l": mpjpe_l}
