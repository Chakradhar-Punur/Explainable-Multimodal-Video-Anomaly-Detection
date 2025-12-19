# utils/temporal_metrics.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, List
import numpy as np


def temporal_iou(seg_a: Tuple[int, int], seg_b: Tuple[int, int]) -> float:
    """
    seg = (start_idx, end_idx) inclusive.
    """
    a0, a1 = seg_a
    b0, b1 = seg_b
    inter0 = max(a0, b0)
    inter1 = min(a1, b1)
    inter = max(0, inter1 - inter0 + 1)
    union = (a1 - a0 + 1) + (b1 - b0 + 1) - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def recall_at_1_iou(pred_segs: List[Tuple[int, int]], gt_segs: List[Tuple[int, int]], thr: float = 0.5) -> float:
    """
    R@1, IoU=thr: for each sample we have one predicted segment and one gt segment.
    """
    assert len(pred_segs) == len(gt_segs)
    hits = 0
    for p, g in zip(pred_segs, gt_segs):
        if temporal_iou(p, g) >= thr:
            hits += 1
    return hits / max(1, len(pred_segs))


def mean_temporal_iou(pred_segs: List[Tuple[int, int]], gt_segs: List[Tuple[int, int]]) -> float:
    assert len(pred_segs) == len(gt_segs)
    vals = [temporal_iou(p, g) for p, g in zip(pred_segs, gt_segs)]
    return float(np.mean(vals)) if len(vals) else 0.0


def best_start_end_from_probs(start_prob: np.ndarray, end_prob: np.ndarray) -> Tuple[int, int]:
    """
    Choose (s,e) maximizing start_prob[s] * end_prob[e] with constraint e>=s.
    O(T^2) but T in your saved I3D features is usually manageable.
    """
    T = int(start_prob.shape[0])
    best_s, best_e = 0, 0
    best_score = -1.0

    # precompute best end from each position onward
    best_end_idx_from = np.zeros(T, dtype=np.int64)
    best_end_val_from = np.zeros(T, dtype=np.float32)
    best_end_idx = T - 1
    best_end_val = float(end_prob[T - 1])
    for i in range(T - 1, -1, -1):
        if float(end_prob[i]) >= best_end_val:
            best_end_val = float(end_prob[i])
            best_end_idx = i
        best_end_idx_from[i] = best_end_idx
        best_end_val_from[i] = best_end_val

    for s in range(T):
        e = int(best_end_idx_from[s])
        score = float(start_prob[s]) * float(end_prob[e])
        if score > best_score:
            best_score = score
            best_s, best_e = s, e
    return int(best_s), int(best_e)
