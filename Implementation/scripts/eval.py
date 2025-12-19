# scripts/eval.py
import argparse
import json
from pathlib import Path
import importlib
import sys
import torch


def _load_checkpoint(ckpt_path: Path, device: torch.device):
    """
    Supports these common checkpoint formats:
    - {"model_state": state_dict, ...}   <-- YOUR train.py saves this
    - {"state_dict": state_dict, ...}
    - {"model": state_dict, ...}
    - raw state_dict
    """
    obj = torch.load(str(ckpt_path), map_location=device)

    if isinstance(obj, dict):
        # IMPORTANT: include "model_state" first (your training saves this key)
        for k in ["model_state", "state_dict", "model", "model_state_dict", "model_state_dict"]:
            if k in obj and isinstance(obj[k], dict):
                return obj[k]
        # maybe it's already a raw state_dict dict
        return obj

    raise ValueError(f"Unrecognized checkpoint format at: {ckpt_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint .pt")
    parser.add_argument("--out", type=str, default="outputs/eval_metrics.json", help="Where to save metrics JSON")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    print("[EVAL] Starting eval...", flush=True)

    project_root = Path(__file__).resolve().parents[1]

    # Resolve checkpoint path
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = (project_root / ckpt_path).resolve()

    if not ckpt_path.exists():
        print(f"[EVAL][ERROR] Checkpoint not found: {ckpt_path}", flush=True)
        sys.exit(1)

    # Resolve config path (REQUIRED)
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (project_root / cfg_path).resolve()

    if not cfg_path.exists():
        print(f"[EVAL][ERROR] config.yaml not found at: {cfg_path}", flush=True)
        sys.exit(1)

    device = torch.device(args.device)
    print(f"[EVAL] Using device: {device}", flush=True)
    print(f"[EVAL] Checkpoint: {ckpt_path}", flush=True)
    print(f"[EVAL] Config: {cfg_path}", flush=True)

    # Import scripts.train
    train = importlib.import_module("scripts.train")

    # Load config using train.py (so format matches exactly)
    if not hasattr(train, "load_config"):
        print("[EVAL][ERROR] scripts.train does not expose load_config().", flush=True)
        sys.exit(1)

    cfg = train.load_config(str(cfg_path))

    # Build model
    if not hasattr(train, "build_model"):
        print("[EVAL][ERROR] scripts.train does not expose build_model(cfg).", flush=True)
        sys.exit(1)

    model = train.build_model(cfg, device=device)
    model.to(device)

    # Load checkpoint weights
    state_dict = _load_checkpoint(ckpt_path, device)
    load_result = model.load_state_dict(state_dict, strict=False)

    # PyTorch returns different types depending on version
    try:
        missing = list(load_result.missing_keys)
        unexpected = list(load_result.unexpected_keys)
    except Exception:
        missing, unexpected = load_result  # older style tuple

    print(f"[EVAL] Loaded ckpt. missing_keys={len(missing)} unexpected_keys={len(unexpected)}", flush=True)
    if len(missing) > 0:
        print("[EVAL] Missing keys (first 20):", missing[:20], flush=True)
    if len(unexpected) > 0:
        print("[EVAL] Unexpected keys (first 20):", unexpected[:20], flush=True)

    # Build loaders (we only need val_loader)
    if not hasattr(train, "build_loaders"):
        print("[EVAL][ERROR] scripts.train does not expose build_loaders(cfg).", flush=True)
        sys.exit(1)

    train_loader, val_loader = train.build_loaders(cfg, device=device)
    if val_loader is None:
        print("[EVAL][ERROR] val_loader is None. Check config.yaml paths.annotations_val", flush=True)
        sys.exit(1)

    # Run validation
    if not hasattr(train, "run_val_epoch"):
        print("[EVAL][ERROR] scripts.train does not expose run_val_epoch(model, loader, device).", flush=True)
        sys.exit(1)

    with torch.no_grad():
        metrics = train.run_val_epoch(model=model, loader=val_loader, device=device)

    if metrics is None:
        print("[EVAL][ERROR] Validation returned None (empty val set?).", flush=True)
        sys.exit(1)

    print("[EVAL] Metrics:", flush=True)
    for k, v in metrics.items():
        print(f"  - {k}: {v}", flush=True)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (project_root / out_path).resolve()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[EVAL] Saved metrics to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
