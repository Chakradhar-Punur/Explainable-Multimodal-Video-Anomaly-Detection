# Evaluate/evaluate_and_explain.py

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch import nn
from tqdm import tqdm

from models.model import MultimodalAnomalyModel, ModelConfig
from utils.dataset import UCAMultimodalDataset
from utils.explainability import compute_clip_importance, compute_token_importance


def collate_fn(batch):
    # simple list-of-dicts → dict-of-lists
    out = {
        "video_id": [b["video_id"] for b in batch],
        "caption": [b["caption"] for b in batch],
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
        "start_time": torch.tensor([b["start_time"] for b in batch], dtype=torch.float32),
        "end_time": torch.tensor([b["end_time"] for b in batch], dtype=torch.float32),
    }
    return out


def train_epoch(model, loader, optimizer, device):
    model.train()
    bce = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    for batch in tqdm(loader, desc="Train", leave=False):
        labels = batch["label"].to(device)

        out = model(batch)
        logits = out["anomaly_logits"]

        loss = bce(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs = []
    all_labels = []

    for batch in tqdm(loader, desc="Eval", leave=False):
        labels = batch["label"].to(device)
        out = model(batch)
        probs = out["anomaly_probs"]

        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())

    all_probs = torch.cat(all_probs)
    all_labels = torch.cat(all_labels)

    # simple accuracy at 0.5 threshold, just for sanity
    preds = (all_probs >= 0.5).float()
    acc = (preds == all_labels).float().mean().item()
    return acc


@torch.no_grad()
def demo_explanations(model, sample_batch, device):
    """
    Run one batch and print out clip/token importance.
    """
    model.eval()
    out = model(sample_batch)

    attn = out["attn"]  # (B, Lt, Tv)
    clip_imp = compute_clip_importance(attn)
    token_imp = compute_token_importance(attn)

    for i, vid in enumerate(sample_batch["video_id"]):
        print(f"\n=== Video {vid} ===")
        print("Caption:", sample_batch["caption"][i])
        print("Clip importance (first 10):", clip_imp[i, :10])
        print("Token importance (first 10):", token_imp[i, :10])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", type=str, default="data/uca_train_annotations.json")
    parser.add_argument("--val_json", type=str, default="data/uca_val_annotations.json")
    parser.add_argument("--feature_root", type=str, default="data/features")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"

    cfg = ModelConfig(
        feature_root=args.feature_root,
        device=device,
        text_max_len=64,
        hidden_dim=512,
        num_heads=8,
    )

    model = MultimodalAnomalyModel(cfg)

    train_ds = UCAMultimodalDataset(args.train_json)
    val_ds = UCAMultimodalDataset(args.val_json)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}")
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_acc = evaluate(model, val_loader, device)
        print(f"  Train loss: {train_loss:.4f} | Val acc (0.5 thr): {val_acc:.4f}")

    # Run a tiny explanation demo on one mini-batch
    sample_batch = next(iter(val_loader))
    demo_explanations(model, sample_batch, device)


if __name__ == "__main__":
    main()
