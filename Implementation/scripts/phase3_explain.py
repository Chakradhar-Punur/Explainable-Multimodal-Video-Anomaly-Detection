# scripts/phase3_explain.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from torch.utils.data import DataLoader
from utils.dataset import UCAMultimodalDataset, collate_ucamultimodal
from models.mdm_model import MDMModel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p.resolve()}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml must parse to a dict")
    return cfg


def load_ckpt_state_dict(ckpt_path: Path, device: torch.device) -> Dict[str, Any]:
    obj = torch.load(str(ckpt_path), map_location=device)
    if isinstance(obj, dict):
        for k in ["model_state", "model", "state_dict", "model_state_dict"]:
            if k in obj and isinstance(obj[k], dict):
                return obj[k]
        return obj
    raise ValueError(f"Unrecognized checkpoint format: {ckpt_path}")


def temporal_gradcam_like(visual_feats: torch.Tensor, target_logit: torch.Tensor) -> np.ndarray:
    """
    Simple Grad-CAM-like temporal importance:
      importance[t] = mean_d( relu( grad * input ) )
    Returns: numpy array shape (T,)
    """
    visual_feats.retain_grad()
    target_logit.sum().backward(retain_graph=True)

    grad = visual_feats.grad
    if grad is None:
        raise RuntimeError("No gradients on visual_feats. (requires_grad=True was not set?)")

    vf = visual_feats.detach()
    g = grad.detach()

    # Support (B,T,D) and (B,D,T)
    if vf.dim() != 3:
        raise ValueError(f"Expected visual_feats 3D, got {vf.shape}")

    # If second dim looks like time (T usually < D=512), treat as (B,T,D)
    if vf.shape[1] < vf.shape[2]:
        imp = torch.relu(g * vf).mean(dim=2)  # (B,T)
    else:
        imp = torch.relu(g * vf).mean(dim=1)  # (B,T)

    imp = imp[0].cpu().numpy()
    imp = imp - imp.min()
    if imp.max() > 1e-8:
        imp = imp / imp.max()
    return imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--num_samples", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    p3 = cfg.get("phase3", {})
    if not isinstance(p3, dict):
        raise ValueError("phase3 must be a dict in config.yaml")

    # project root (where config.yaml lives)
    project_root = Path(args.config).resolve().parent

    device_str = args.device or p3.get("device", cfg.get("device", "cpu"))
    device = torch.device(str(device_str).lower())
    print(f"[P3] device={device}", flush=True)

    # ---- REQUIRED CHECKS ----
    # MDMModel expects cfg['video']['feature_dim']
    if "video" not in cfg or not isinstance(cfg["video"], dict) or "feature_dim" not in cfg["video"]:
        raise ValueError(
            "[P3] Your config.yaml is missing top-level:\n"
            "video:\n"
            "  feature_dim: 512\n"
            "Add it and retry."
        )

    # ckpt (phase1)
    ckpt_phase1 = Path(p3.get("ckpt_phase1", "outputs/best_model.pt"))
    if not ckpt_phase1.is_absolute():
        ckpt_phase1 = (project_root / ckpt_phase1).resolve()
    if not ckpt_phase1.exists():
        raise FileNotFoundError(f"[P3] phase1 ckpt not found: {ckpt_phase1}")

    # annotations / features
    ann_val = p3.get("annotations_val", cfg.get("paths", {}).get("annotations_val"))
    feature_root = p3.get("feature_root", cfg.get("paths", {}).get("feature_root"))
    if not ann_val or not feature_root:
        raise ValueError("[P3] Need phase3.annotations_val and phase3.feature_root (or paths.*)")

    ann_val = Path(ann_val)
    if not ann_val.is_absolute():
        ann_val = (project_root / ann_val).resolve()

    feature_root = Path(feature_root)
    if not feature_root.is_absolute():
        feature_root = (project_root / feature_root).resolve()

    # output dir (support both keys: out_dir and output_dir)
    out_dir = p3.get("out_dir", None) or p3.get("output_dir", None) or "outputs/phase3"
    out_dir = Path(out_dir)
    if not out_dir.is_absolute():
        out_dir = (project_root / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    num_samples = args.num_samples or int(p3.get("num_samples", 20))

    # optional phase2 predictions
    phase2_preds = {}
    phase2_preds_path = p3.get("phase2_predictions_val", None)
    if phase2_preds_path:
        pp = Path(phase2_preds_path)
        if not pp.is_absolute():
            pp = (project_root / pp).resolve()
        if pp.exists():
            try:
                phase2_preds = json.loads(pp.read_text(encoding="utf-8"))
            except Exception:
                phase2_preds = {}

    # dataset/loader (use Phase1 tokenizer settings)
    text_cfg = cfg.get("text", {})
    tokenizer_name = text_cfg.get("model_name", "distilbert-base-uncased")
    max_length = int(text_cfg.get("max_length", 64))

    ds = UCAMultimodalDataset(
        annotations_path=str(ann_val),
        feature_root=str(feature_root),
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        classes=["Normal", "Anomaly"],
        require_features=True,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_ucamultimodal)

    # build model + load ckpt (IMPORTANT: pass FULL cfg)
    model = MDMModel(cfg).to(device)
    sd = load_ckpt_state_dict(ckpt_phase1, device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[P3] loaded ckpt. missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    model.eval()

    exports = []
    n_done = 0

    for batch in loader:
        if n_done >= num_samples:
            break

        # move tensors
        for k, v in list(batch.items()):
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        visual_feats = batch["visual_feats"]
        visual_feats.requires_grad_(True)

        out = model(
            visual_feats=visual_feats,
            visual_mask=batch.get("visual_mask", None),
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_attn=True,
        )

        logits = out["logits"] if isinstance(out, dict) and "logits" in out else out
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy().tolist()

        pred_cls = int(np.argmax(probs))
        anomaly_prob = float(probs[1]) if len(probs) > 1 else float(probs[0])
        target_logit = logits[:, 1] if logits.shape[1] > 1 else logits[:, 0]

        model.zero_grad(set_to_none=True)
        imp = temporal_gradcam_like(visual_feats, target_logit)

        caption = batch.get("caption", None)
        if isinstance(caption, (list, tuple)) and len(caption) > 0:
            caption = caption[0]
        elif not isinstance(caption, str):
            caption = None

        video_id = batch.get("video_id", None)
        if isinstance(video_id, (list, tuple)) and len(video_id) > 0:
            video_id = video_id[0]

        def _scalar(x):
            if x is None:
                return None
            if torch.is_tensor(x):
                return float(x.detach().cpu().item())
            if isinstance(x, (list, tuple)) and len(x) > 0:
                if torch.is_tensor(x[0]):
                    return float(x[0].detach().cpu().item())
                if isinstance(x[0], (int, float)):
                    return float(x[0])
            if isinstance(x, (int, float)):
                return float(x)
            return None

        gt = {
            "label": _scalar(batch.get("label", None)),
            "start_time": _scalar(batch.get("start_time", None)),
            "end_time": _scalar(batch.get("end_time", None)),
        }

        pred_loc = None
        if phase2_preds and video_id is not None:
            if isinstance(phase2_preds, dict) and video_id in phase2_preds:
                pred_loc = phase2_preds[video_id]
            elif isinstance(phase2_preds, list):
                for r in phase2_preds:
                    if isinstance(r, dict) and r.get("video_id") == video_id:
                        pred_loc = r
                        break

        exports.append(
            {
                "video_id": video_id,
                "caption": caption,
                "probs": {"normal": float(probs[0]), "anomaly": anomaly_prob} if len(probs) > 1 else {"score": anomaly_prob},
                "pred_class": "Anomaly" if pred_cls == 1 else "Normal",
                "gt": gt,
                "phase2_pred": pred_loc,
                "temporal_importance": imp.tolist(),
            }
        )

        # optional plot
        try:
            import matplotlib.pyplot as plt
            fig = plt.figure()
            plt.plot(imp)
            plt.title(f"{video_id} | anomaly_prob={anomaly_prob:.3f}")
            plt.xlabel("time step")
            plt.ylabel("importance (0..1)")
            fig.savefig(out_dir / f"imp_{n_done:03d}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        except Exception:
            pass

        n_done += 1
        if n_done % 5 == 0:
            print(f"[P3] exported {n_done}/{num_samples}", flush=True)

    out_json = out_dir / "phase3_explanations.json"
    out_json.write_text(json.dumps(exports, indent=2), encoding="utf-8")
    print(f"[P3] saved: {out_json.resolve()}", flush=True)
    print(f"[P3] saved plots to: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
