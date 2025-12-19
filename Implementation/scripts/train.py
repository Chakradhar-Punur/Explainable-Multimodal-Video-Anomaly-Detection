# scripts/train.py
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.dataset import UCAMultimodalDataset, collate_ucamultimodal
from utils.metrics import compute_binary_metrics
from models.mdm_model import MDMModel


# -----------------------------
# Utils
# -----------------------------
def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config.yaml not found at: {path.resolve()}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml did not parse into a dict.")
    return cfg


def to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def get_float(x, default: float) -> float:
    if x is None:
        return float(default)
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        return float(x.strip())
    return float(default)


def get_int(x, default: int) -> int:
    if x is None:
        return int(default)
    if isinstance(x, int):
        return int(x)
    if isinstance(x, float):
        return int(x)
    if isinstance(x, str):
        return int(float(x.strip()))
    return int(default)


def get_device(cfg: Dict[str, Any]) -> torch.device:
    device_str = str(cfg.get("device", "cpu")).lower().strip()
    if device_str == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available. Falling back to CPU.")
        device_str = "cpu"
    return torch.device(device_str)


# -----------------------------
# Public builders (needed for eval.py)
# -----------------------------
def build_model(cfg: Dict[str, Any], device: Optional[torch.device] = None) -> nn.Module:
    """
    Build the model exactly like training.
    Exposed so scripts/eval.py can reuse it.
    """
    if device is None:
        device = get_device(cfg)
    model = MDMModel(cfg).to(device)
    return model


def build_loaders(cfg: Dict[str, Any], device: Optional[torch.device] = None) -> Tuple[DataLoader, Optional[DataLoader]]:
    """
    Build train/val loaders exactly like training.
    Exposed so scripts/eval.py can reuse it.
    """
    if device is None:
        device = get_device(cfg)

    # Train hyperparams needed for loader
    train_cfg = cfg.get("train", {})
    batch_size = get_int(train_cfg.get("batch_size", 4), 4)
    num_workers = get_int(train_cfg.get("num_workers", 0), 0)

    # Paths
    paths = cfg.get("paths", {})
    ann_train = paths.get("annotations_train")
    ann_val = paths.get("annotations_val")
    feature_root = paths.get("feature_root")

    if not ann_train or not feature_root:
        raise ValueError("config.yaml must include paths.annotations_train and paths.feature_root")

    # Tokenizer config
    text_cfg = cfg.get("text", {})
    tokenizer_name = text_cfg.get("model_name", "distilbert-base-uncased")
    max_length = get_int(text_cfg.get("max_length", 64), 64)

    # Datasets
    train_ds = UCAMultimodalDataset(
        annotations_path=ann_train,
        feature_root=feature_root,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        classes=["Normal", "Anomaly"],
        require_features=True,
    )

    val_ds = None
    if ann_val:
        val_ds = UCAMultimodalDataset(
            annotations_path=ann_val,
            feature_root=feature_root,
            tokenizer_name=tokenizer_name,
            max_length=max_length,
            classes=["Normal", "Anomaly"],
            require_features=True,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_ucamultimodal,
    )

    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_ucamultimodal,
        )

    return train_loader, val_loader


# -----------------------------
# Train / Eval
# -----------------------------
def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 0.0,
    log_every: int = 50,
) -> float:
    model.train()
    running = 0.0
    n_steps = 0

    for step, batch in enumerate(loader, start=1):
        batch = to_device(batch, device)

        out = model(
            visual_feats=batch["visual_feats"],
            visual_mask=batch.get("visual_mask", None),
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_attn=False,
        )

        logits = out["logits"] if isinstance(out, dict) else out
        loss = nn.CrossEntropyLoss()(logits, batch["y_cls"])

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        optimizer.step()

        running += float(loss.item())
        n_steps += 1

        if log_every and step % log_every == 0:
            print(f"[TRAIN] step={step} loss={loss.item():.4f}")

    return running / max(n_steps, 1)


@torch.no_grad()
def run_val_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Optional[Dict[str, float]]:
    model.eval()

    all_probs = []
    all_targets = []

    for batch in loader:
        batch = to_device(batch, device)

        out = model(
            visual_feats=batch["visual_feats"],
            visual_mask=batch.get("visual_mask", None),
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_attn=False,
        )

        logits = out["logits"] if isinstance(out, dict) else out
        probs = torch.softmax(logits, dim=1)[:, 1]  # probability of "Anomaly"

        all_probs.append(probs.detach().cpu())
        all_targets.append(batch["y_cls"].detach().cpu())

    if len(all_probs) == 0:
        return None

    y_score = torch.cat(all_probs).numpy()
    y_true = torch.cat(all_targets).numpy()

    metrics = compute_binary_metrics(y_true=y_true, y_score=y_score)
    return metrics


def main():
    cfg = load_config("config.yaml")

    # Device
    device = get_device(cfg)
    print(f"[INFO] Using device: {device}")

    # Train hyperparams
    train_cfg = cfg.get("train", {})
    lr = get_float(train_cfg.get("lr", 1e-4), 1e-4)
    batch_size = get_int(train_cfg.get("batch_size", 4), 4)
    num_epochs = get_int(train_cfg.get("num_epochs", 20), 20)
    weight_decay = get_float(train_cfg.get("weight_decay", 0.0), 0.0)
    grad_clip = get_float(train_cfg.get("grad_clip", 0.0), 0.0)
    log_every = get_int(train_cfg.get("log_every", 50), 50)

    print(f"[INFO] lr={lr}, batch_size={batch_size}, epochs={num_epochs}, weight_decay={weight_decay}, grad_clip={grad_clip}")

    # Loaders
    train_loader, val_loader = build_loaders(cfg, device=device)
    val_size = len(val_loader.dataset) if val_loader is not None else 0
    print(f"[INFO] Train size: {len(train_loader.dataset)} | Val size: {val_size}")

    # Model
    model = build_model(cfg, device=device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    # Output dir
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_model.pt"

    best_auc = -1.0

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        train_loss = run_train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            grad_clip=grad_clip,
            log_every=log_every,
        )
        print(f"[INFO] Epoch {epoch}: train_loss={train_loss:.4f}")

        if val_loader is not None:
            metrics = run_val_epoch(model=model, loader=val_loader, device=device)

            if metrics is None:
                print("[WARN] Val dataset is empty (val_size=0). Skipping validation metrics.")
            else:
                msg = " | ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
                print(f"[VAL] {msg}")

                auc = float(metrics.get("auc", 0.0))
                if auc > best_auc:
                    best_auc = auc
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state": model.state_dict(),
                            "optimizer_state": optimizer.state_dict(),
                            "cfg": cfg,
                            "metrics": metrics,
                        },
                        ckpt_path,
                    )
                    print(f"[OK] Saved best checkpoint to: {ckpt_path} (auc={best_auc:.4f})")

        dt = time.time() - t0
        print(f"[INFO] Epoch {epoch} done in {dt/60:.1f} min")

    print("[DONE] Training finished.")
    print(f"[INFO] Best AUC: {best_auc:.4f} (if val existed)")


if __name__ == "__main__":
    main()
