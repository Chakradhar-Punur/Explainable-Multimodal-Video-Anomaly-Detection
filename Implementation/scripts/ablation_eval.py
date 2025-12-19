# scripts/ablation_eval.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from utils.dataset import UCAMultimodalDataset, collate_ucamultimodal
from utils.metrics import compute_binary_metrics
from models.mdm_model import MDMModel


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config.yaml not found: {p.resolve()}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml did not parse into a dict")
    return cfg


def load_ckpt_state_dict(ckpt_path: Path, device: torch.device) -> Dict[str, Any]:
    obj = torch.load(str(ckpt_path), map_location=device)
    if isinstance(obj, dict):
        for k in ["model_state", "model", "state_dict", "model_state_dict"]:
            if k in obj and isinstance(obj[k], dict):
                return obj[k]
        # could already be a state_dict
        return obj
    raise ValueError(f"Unrecognized checkpoint format: {ckpt_path}")


def fpr_at_recall(y_true: np.ndarray, y_score: np.ndarray, recall_target: float = 0.80) -> float:
    """
    Compute False Positive Rate at a target Recall.
    We scan thresholds over unique scores (descending), find first point where recall >= target.
    """
    y_true = (y_true.astype(int) > 0).astype(int)
    y_score = y_score.astype(float)

    P = float((y_true == 1).sum())
    N = float((y_true == 0).sum())
    if P == 0 or N == 0:
        return float("nan")

    # sort thresholds high->low
    thresholds = np.unique(y_score)[::-1]
    best_fpr = None

    for thr in thresholds:
        y_pred = (y_score >= thr).astype(int)
        TP = float(((y_pred == 1) & (y_true == 1)).sum())
        FP = float(((y_pred == 1) & (y_true == 0)).sum())

        recall = TP / (P + 1e-12)
        fpr = FP / (N + 1e-12)

        if recall >= recall_target:
            best_fpr = fpr
            break

    if best_fpr is None:
        # never reached target recall
        return float("nan")
    return float(best_fpr)


@torch.no_grad()
def run_eval(
    model: MDMModel,
    loader: DataLoader,
    device: torch.device,
    ablate_text: bool = False,
    ablate_video: bool = False,
    ablate_cross_attn: bool = False,
) -> Tuple[Dict[str, float], int]:
    model.eval()

    all_probs = []
    all_targets = []

    for batch in loader:
        # move tensors
        for k, v in list(batch.items()):
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        out = model(
            visual_feats=batch["visual_feats"],
            visual_mask=batch.get("visual_mask", None),
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_attn=False,
            ablate_text=ablate_text,
            ablate_video=ablate_video,
            ablate_cross_attn=ablate_cross_attn,
        )

        logits = out["logits"] if isinstance(out, dict) else out
        probs = F.softmax(logits, dim=1)[:, 1]  # P(Anomaly)

        all_probs.append(probs.detach().cpu())
        # dataset uses y_cls in Phase 1 pipeline
        all_targets.append(batch["y_cls"].detach().cpu())

    if len(all_probs) == 0:
        return {}, 0

    y_score = torch.cat(all_probs).numpy()
    y_true = torch.cat(all_targets).numpy().astype(int)

    metrics = compute_binary_metrics(y_true=y_true, y_score=y_score)  # usually auc, precision, recall, f1, etc.
    metrics["fpr_at_80_recall"] = fpr_at_recall(y_true=y_true, y_score=y_score, recall_target=0.80)

    return metrics, int(len(y_true))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--ckpt", default=None, help="Override ckpt path (else uses phase3.ckpt_phase1 or outputs/best_model.pt)")
    ap.add_argument("--split", default="val", choices=["val"], help="For now, uses val split from config.yaml")
    ap.add_argument("--out", default="outputs/ablation_results.json")
    args = ap.parse_args()

    cfg = load_config(args.config)

    device_str = args.device or cfg.get("device", "cpu")
    device = torch.device(str(device_str).lower())
    print(f"[ABL] device={device}", flush=True)

    # Resolve checkpoint
    ckpt = None
    if args.ckpt:
        ckpt = Path(args.ckpt)
    else:
        # prefer phase3 ckpt if present
        p3 = cfg.get("phase3", {}) if isinstance(cfg.get("phase3", {}), dict) else {}
        ckpt = Path(p3.get("ckpt_phase1", "outputs/best_model.pt"))

    if not ckpt.exists():
        raise FileNotFoundError(f"[ABL] checkpoint not found: {ckpt.resolve()}")

    # Dataset paths
    paths = cfg.get("paths", {})
    ann_val = paths.get("annotations_val", None)
    feature_root = paths.get("feature_root", None)

    if not ann_val or not feature_root:
        raise ValueError("[ABL] Missing paths.annotations_val or paths.feature_root in config.yaml")

    # Text config
    text_cfg = cfg.get("text", {})
    tokenizer_name = text_cfg.get("model_name", "distilbert-base-uncased")
    max_length = int(text_cfg.get("max_length", 64))

    ds = UCAMultimodalDataset(
        annotations_path=ann_val,
        feature_root=feature_root,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        classes=["Normal", "Anomaly"],
        require_features=True,
    )

    loader = DataLoader(
        ds,
        batch_size=4,   # eval batch size (safe)
        shuffle=False,
        num_workers=0,
        collate_fn=collate_ucamultimodal,
    )

    # Build model + load weights
    model = MDMModel(cfg).to(device)
    sd = load_ckpt_state_dict(ckpt, device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[ABL] loaded ckpt: {ckpt} | missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    # Run ablations
    runs = [
        ("full", dict(ablate_text=False, ablate_video=False, ablate_cross_attn=False)),
        ("no_text", dict(ablate_text=True, ablate_video=False, ablate_cross_attn=False)),
        ("no_video", dict(ablate_text=False, ablate_video=True, ablate_cross_attn=False)),
        ("no_cross_attn", dict(ablate_text=False, ablate_video=False, ablate_cross_attn=True)),
    ]

    results: Dict[str, Any] = {
        "checkpoint": str(ckpt),
        "num_samples": len(ds),
        "runs": {}
    }

    for name, flags in runs:
        metrics, n = run_eval(model, loader, device, **flags)
        results["runs"][name] = {"flags": flags, "n": n, "metrics": metrics}
        if metrics:
            pretty = " | ".join([f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float)) and not np.isnan(v)])
        else:
            pretty = "(no metrics)"
        print(f"[ABL] {name}: {pretty}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[ABL] saved: {out_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
