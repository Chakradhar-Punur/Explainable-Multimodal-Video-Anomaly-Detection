# scripts/dump_phase1_predictions.py
import argparse, json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from utils.dataset import UCAMultimodalDataset, collate_ucamultimodal
from models.mdm_model import MDMModel


def load_config(path: str):
    p = Path(path)
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def load_ckpt_state_dict(ckpt_path: Path, device: torch.device):
    obj = torch.load(str(ckpt_path), map_location=device)
    if isinstance(obj, dict):
        for k in ["model_state", "model", "state_dict", "model_state_dict"]:
            if k in obj and isinstance(obj[k], dict):
                return obj[k]
        return obj
    raise ValueError("Unknown checkpoint format")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ckpt", default="outputs/best_model.pt")
    ap.add_argument("--split", choices=["train", "val"], default="val")
    ap.add_argument("--out", default="outputs/phase1_val_predictions.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device)

    ann_path = cfg["paths"]["annotations_val"] if args.split == "val" else cfg["paths"]["annotations_train"]
    feature_root = cfg["paths"]["feature_root"]

    # Load annotations to get labels (and optionally video_id) reliably
    ann_list = json.loads(Path(ann_path).read_text(encoding="utf-8"))
    labels_all = [int(a.get("label", 0)) for a in ann_list]
    video_ids_all = [a.get("video_id", None) for a in ann_list]

    tokenizer_name = cfg["text"]["model_name"]
    max_length = int(cfg["text"]["max_length"])

    ds = UCAMultimodalDataset(
        annotations_path=ann_path,
        feature_root=feature_root,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        classes=["Normal", "Anomaly"],
        require_features=True,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=0,
        collate_fn=collate_ucamultimodal
    )

    model = MDMModel(cfg).to(device)
    sd = load_ckpt_state_dict(Path(args.ckpt), device)
    model.load_state_dict(sd, strict=False)
    model.eval()

    rows = []
    idx = 0  # pointer into annotations order

    with torch.no_grad():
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
            )

            logits = out["logits"]
            probs = F.softmax(logits, dim=1)  # (B,2)
            anomaly_probs = probs[:, 1].detach().cpu().tolist()

            bsz = len(anomaly_probs)
            y_slice = labels_all[idx: idx + bsz]
            vid_slice = video_ids_all[idx: idx + bsz]
            idx += bsz

            for vid, y, p in zip(vid_slice, y_slice, anomaly_probs):
                rows.append({
                    "video_id": vid,
                    "label": int(y),
                    "anomaly_prob": float(p)
                })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[dump_phase1] saved {len(rows)} rows -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
