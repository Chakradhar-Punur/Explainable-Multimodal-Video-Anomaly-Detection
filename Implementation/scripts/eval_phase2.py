# scripts/eval_phase2.py
import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import Dataset, DataLoader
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
        enc = self.tok(
            cap,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "video_id": it.get("video_id", ""),
            "video_path": it.get("video_path", ""),
            "caption": cap,
            "start_time": float(it.get("start_time", 0.0)),
            "end_time": float(it.get("end_time", 0.0)),
            "label": float(it.get("label", 0.0)),
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }


def interval_iou(ps, pe, ts, te, eps=1e-9):
    inter = max(0.0, min(pe, te) - max(ps, ts))
    union = max(eps, max(pe, te) - min(ps, ts))
    return inter / union


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=str)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    p2 = cfg["phase2"]

    device = torch.device(args.device)

    # Pick split annotations
    ann_path = p2["val_annotations"] if args.split == "val" else p2["train_annotations"]

    tokenizer = AutoTokenizer.from_pretrained(p2["text_model"])
    ds = Phase2Dataset(ann_path, tokenizer, p2["max_length"])
    loader = DataLoader(ds, batch_size=16, shuffle=False)

    model = Phase2Localizer(text_model=p2["text_model"]).to(device)
    ckpt_obj = torch.load(args.ckpt, map_location=device)
    state = ckpt_obj["model_state"] if isinstance(ckpt_obj, dict) and "model_state" in ckpt_obj else ckpt_obj
    model.load_state_dict(state, strict=True)
    model.eval()

    preds = []
    ious = []
    correct = 0
    n = 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)

            out = model(input_ids, attn)  # [B,3]
            ps = out[:, 0].cpu().tolist()
            pe = out[:, 1].cpu().tolist()
            conf = torch.sigmoid(out[:, 2]).cpu().tolist()

            for i in range(len(ps)):
                pstart = min(ps[i], pe[i])
                pend = max(ps[i], pe[i])

                tstart = float(batch["start_time"][i])
                tend = float(batch["end_time"][i])
                y = float(batch["label"][i])

                py = 1.0 if conf[i] >= 0.5 else 0.0
                correct += 1 if py == y else 0
                n += 1

                if y >= 0.5:
                    ious.append(interval_iou(pstart, pend, tstart, tend))

                preds.append({
                    "video_id": batch["video_id"][i],
                    "video_path": batch["video_path"][i],
                    "gt_start": tstart,
                    "gt_end": tend,
                    "gt_label": y,
                    "pred_start": float(pstart),
                    "pred_end": float(pend),
                    "pred_conf": float(conf[i]),
                })

    metrics = {
        "split": args.split,
        "acc_conf": correct / max(n, 1),
        "mean_iou_anomaly": (sum(ious) / max(len(ious), 1)) if len(ious) else 0.0,
        "num_samples": n,
        "num_anomaly": len(ious),
    }

    out_metrics = Path(p2["output_metrics"])
    out_preds = Path(p2["output_predictions"])
    out_metrics.parent.mkdir(parents=True, exist_ok=True)

    out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    out_preds.write_text(json.dumps(preds[:200], indent=2), encoding="utf-8")  # store first 200 rows (file stays small)

    print("[P2][EVAL] metrics:", metrics)
    print(f"[P2][EVAL] saved metrics -> {out_metrics}")
    print(f"[P2][EVAL] saved sample predictions (first 200) -> {out_preds}")


if __name__ == "__main__":
    main()
