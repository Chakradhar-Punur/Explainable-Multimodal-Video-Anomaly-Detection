# utils/metrics.py
from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_fscore_support,
    accuracy_score,
)

ArrayLike = Union[np.ndarray, torch.Tensor, list]


def _to_numpy(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def compute_binary_metrics(
    y_true: ArrayLike,
    y_score: Optional[ArrayLike] = None,
    y_prob: Optional[ArrayLike] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Binary classification metrics.

    Inputs:
      - y_true: (N,) 0/1 labels
      - y_score or y_prob: (N,) probability/score for positive class (class=1)
      - threshold: converts scores to predicted labels

    Returns:
      dict with auc, acc, precision, recall, f1
    """
    y_true = _to_numpy(y_true).astype(int).reshape(-1)

    if y_score is None and y_prob is None:
        raise ValueError("Provide y_score or y_prob (positive-class probabilities).")

    score = _to_numpy(y_score if y_score is not None else y_prob).reshape(-1)

    # Pred labels from threshold
    y_pred = (score >= float(threshold)).astype(int)

    # AUC can fail if only one class present in y_true
    auc = float("nan")
    try:
        if len(np.unique(y_true)) >= 2:
            auc = float(roc_auc_score(y_true, score))
    except Exception:
        auc = float("nan")

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)

    return {
        "auc": float(auc),
        "acc": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }
