# scripts/train_phase2.py
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import yaml
from transformers import AutoTokenizer

from models.phase2_localizer import Phase2Localizer


class Phase2Dataset(Dataset):
    def __init__(self, ann_path: str, tokenizer, max_len: int):
        self.items = json.loads(Path(ann_path).read_text(encoding="utf-8"))
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        cap = it.get("caption", "")
        label = float(it.get("label", 0))

        # For normal samples, start/end may not be meaningful; we still store them safely
        st = float(it.get("start_time", 0.0))
        en = float(it.get("end_time", 0.0))

        enc = self.tok(
            cap,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "start_time": torch.tensor(st, dtype=torch.float32),
            "end_time": torch.tensor(en, dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.float32),
        }


def interval_iou(ps, pe, ts, te, eps=1e-9):
    # ps<=pe and ts<=te
    inter = torch.clamp(torch.min(pe, te) - torch.max(ps, ts), min=0.0)
    union = torch.clamp(torch.max(pe, te) - torch.min(ps, ts), min=eps)
    return inter / union


def main():
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    p2 = cfg["phase2"]

    device = torch.device(str(cfg.get("device", "cpu")).lower().strip())

    tokenizer = AutoTokenizer.from_pretrained(p2["text_model"])

    train_ds = Phase2Dataset(p2["train_annotations"], tokenizer, p2["max_length"])
    val_ds = Phase2Dataset(p2["val_annotations"], tokenizer, p2["max_length"])

    train_loader = DataLoader(
        train_ds,
        batch_size=int(p2["batch_size"]),
        shuffle=True,
        num_workers=int(p2.get("num_workers", 0)),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(p2["batch_size"]),
        shuffle=False,
        num_workers=int(p2.get("num_workers", 0)),
    )

    model = Phase2Localizer(text_model=p2["text_model"]).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(p2["lr"]),
        weight_decay=float(p2.get("weight_decay", 0.0)),
    )

    # Losses:
    # - start/end regression only for anomaly samples (label==1)
    reg_loss = nn.SmoothL1Loss(reduction="none")
    cls_loss = nn.BCEWithLogitsLoss()

    best_val = -1.0
    ckpt_path = Path(p2["output_ckpt"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = int(p2["epochs"])
    print(f"[P2] device={device} train={len(train_ds)} val={len(val_ds)} epochs={epochs}")

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            st = batch["start_time"].to(device)
            en = batch["end_time"].to(device)
            y = batch["label"].to(device)

            pred = model(input_ids, attn)  # [B,3]
            ps = pred[:, 0]
            pe = pred[:, 1]
            logit = pred[:, 2]

            # ensure predicted interval is ordered
            ps2 = torch.min(ps, pe)
            pe2 = torch.max(ps, pe)

            # regression only where y==1
            mask = (y > 0.5).float()

            ls = reg_loss(ps2, st) * mask
            le = reg_loss(pe2, en) * mask
            reg = (ls + le).sum() / (mask.sum() + 1e-9)

            cls = cls_loss(logit, y)

            loss = reg + cls

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            total += float(loss.item())

        train_loss = total / max(len(train_loader), 1)

        # quick validation IoU over anomaly samples + accuracy for confidence
        model.eval()
        with torch.no_grad():
            ious = []
            correct = 0
            n = 0

            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attn = batch["attention_mask"].to(device)
                st = batch["start_time"].to(device)
                en = batch["end_time"].to(device)
                y = batch["label"].to(device)

                pred = model(input_ids, attn)
                ps = pred[:, 0]
                pe = pred[:, 1]
                logit = pred[:, 2]

                ps2 = torch.min(ps, pe)
                pe2 = torch.max(ps, pe)

                prob = torch.sigmoid(logit)
                pred_y = (prob >= 0.5).float()

                correct += int((pred_y == y).sum().item())
                n += int(y.numel())

                mask = (y > 0.5)
                if mask.any():
                    iou = interval_iou(ps2[mask], pe2[mask], st[mask], en[mask])
                    ious.append(iou.detach().cpu())

            mean_iou = float(torch.cat(ious).mean().item()) if len(ious) else 0.0
            acc = correct / max(n, 1)

        score = mean_iou + acc * 0.1  # small tie-break using acc
        dt = (time.time() - t0) / 60.0

        print(f"[P2] epoch={ep} train_loss={train_loss:.4f} val_mean_iou={mean_iou:.4f} val_acc={acc:.4f} ({dt:.1f} min)")

        if score > best_val:
            best_val = score
            torch.save(
                {
                    "epoch": ep,
                    "model_state": model.state_dict(),
                    "cfg": cfg,
                    "val_mean_iou": mean_iou,
                    "val_acc": acc,
                },
                ckpt_path,
            )
            print(f"[P2] saved best -> {ckpt_path} (score={best_val:.4f})")

    print("[P2] training finished.")


if __name__ == "__main__":
    main()
