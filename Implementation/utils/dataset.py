# utils/dataset.py

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


# Common anomaly class prefixes in UCA/UCF-Crime naming
UCA_CLASSES = {
    "Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion", "Fighting",
    "RoadAccidents", "Robbery", "Shooting", "Shoplifting", "Stealing", "Vandalism",
    "Normal", "Normal_Videos", "Training_Normal_Videos_Anomaly"
}


def _safe_get(d: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def infer_class_from_video_id(video_id: str) -> str:
    """
    UCA video_id usually looks like:
      Abuse001_x264, Arson018_x264, Normal_Videos_123_x264, etc.
    """
    prefix = video_id.split("_")[0]
    # Handle Normal_Videos_XXX naming
    if video_id.startswith("Normal_Videos") or video_id.startswith("Training_Normal_Videos_Anomaly"):
        return "Normal"
    if prefix in UCA_CLASSES:
        return prefix
    # fallback: treat unknown as anomaly (you can change this policy)
    return "Unknown"


@dataclass
class UCASample:
    video_id: str
    caption: str
    label_name: str
    # Optional temporal information (in seconds, if present in JSON)
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None


class UCAMultimodalDataset(Dataset):
    """
    Proposal-aligned dataset:
      - Visual: precomputed clip features per video saved as .pt (shape: [num_clips, D])
      - Text: DistilBERT tokens from caption
      - Targets:
          * classification label (Normal vs anomaly class)
          * optional temporal targets if timestamps exist (mapped to clip indices if possible)

    IMPORTANT:
    - Your feature files are saved as: data/features/<video_id>.pt
    - Each .pt is expected to be a Tensor [num_clips, D]
    """

    def __init__(
        self,
        annotations_path: str | Path,
        feature_root: str | Path,
        tokenizer_name: str = "distilbert-base-uncased",
        max_length: int = 64,
        classes: Optional[List[str]] = None,
        require_features: bool = True,
    ):
        self.annotations_path = Path(annotations_path)
        self.feature_root = Path(feature_root)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        raw = json.loads(self.annotations_path.read_text(encoding="utf-8"))

        # Some UCA files are { "annotations": [...] }. Others are just a list.
        items = raw["annotations"] if isinstance(raw, dict) and "annotations" in raw else raw
        if not isinstance(items, list):
            raise ValueError(f"Unexpected annotation format in {self.annotations_path}")

        self.samples: List[UCASample] = []
        for it in items:
            vid = _safe_get(it, ["video_id", "vid", "video", "id"])
            if vid is None:
                continue

            caption = _safe_get(it, ["sentence", "caption", "text", "query"], default="")
            caption = (caption or "").strip()
            if caption == "":
                # If your pipeline needs captions always, you can skip here instead.
                caption = " "

            # temporal keys vary a lot across exports
            start_sec = _safe_get(it, ["start", "start_sec", "start_time", "ts_start"])
            end_sec = _safe_get(it, ["end", "end_sec", "end_time", "ts_end"])

            # normalize to float if present
            try:
                start_sec = float(start_sec) if start_sec is not None else None
            except Exception:
                start_sec = None
            try:
                end_sec = float(end_sec) if end_sec is not None else None
            except Exception:
                end_sec = None

            label_name = infer_class_from_video_id(vid)

            # Optionally skip if features are missing
            if require_features:
                fpath = self.feature_root / f"{vid}.pt"
                if not fpath.exists():
                    continue

            self.samples.append(UCASample(
                video_id=vid,
                caption=caption,
                label_name=label_name,
                start_sec=start_sec,
                end_sec=end_sec
            ))

        # Build label map
        if classes is None:
            # Default: binary Normal vs Anomaly
            classes = ["Normal", "Anomaly"]
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self) -> int:
        return len(self.samples)

    def _label_to_int(self, label_name: str) -> int:
        if "Anomaly" in self.class_to_idx:
            return self.class_to_idx["Normal"] if label_name == "Normal" else self.class_to_idx["Anomaly"]
        # multiclass mode if you pass explicit classes
        return self.class_to_idx.get(label_name, 0)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]

        # --- visual ---
        feat_path = self.feature_root / f"{s.video_id}.pt"
        visual = torch.load(feat_path, map_location="cpu")

        if not torch.is_tensor(visual):
            raise ValueError(f"Feature file is not a Tensor: {feat_path}")

        # Ensure shape [T, D]
        if visual.dim() == 1:
            visual = visual.unsqueeze(0)

        # --- text ---
        tok = self.tokenizer(
            s.caption,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].squeeze(0)         # [L]
        attention_mask = tok["attention_mask"].squeeze(0)  # [L]

        # --- targets ---
        y_cls = torch.tensor(self._label_to_int(s.label_name), dtype=torch.long)

        # Optional temporal target (clip indices). Only valid if timestamps exist.
        # Mapping seconds->clip index requires knowing video duration OR fps/clip_duration.
        # If you later store duration in JSON, you can enable proper mapping here.
        temporal = {
            "start_sec": s.start_sec,
            "end_sec": s.end_sec,
            "start_clip": None,
            "end_clip": None,
        }

        return {
            "video_id": s.video_id,
            "visual_feats": visual.float(),        # [T, D]
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "y_cls": y_cls,
            "temporal": temporal,
            "caption": s.caption,
        }


def collate_ucamultimodal(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Pads variable-length visual clip sequences to max_T in batch.
    """
    video_ids = [b["video_id"] for b in batch]
    captions = [b.get("caption", "") for b in batch]

    # Text is already fixed-length due to tokenizer max_length
    input_ids = torch.stack([b["input_ids"] for b in batch], dim=0)          # [B, L]
    attention_mask = torch.stack([b["attention_mask"] for b in batch], dim=0)  # [B, L]
    y_cls = torch.stack([b["y_cls"] for b in batch], dim=0)                  # [B]

    visuals = [b["visual_feats"] for b in batch]
    lengths = torch.tensor([v.shape[0] for v in visuals], dtype=torch.long)  # [B]
    max_T = int(lengths.max().item())
    D = visuals[0].shape[1]

    padded = torch.zeros((len(batch), max_T, D), dtype=torch.float32)
    vis_mask = torch.zeros((len(batch), max_T), dtype=torch.bool)

    for i, v in enumerate(visuals):
        t = v.shape[0]
        padded[i, :t] = v
        vis_mask[i, :t] = True

    temporal = [b.get("temporal", {}) for b in batch]

    return {
        "video_ids": video_ids,
        "captions": captions,
        "visual_feats": padded,      # [B, T, D]
        "visual_mask": vis_mask,     # [B, T]
        "input_ids": input_ids,      # [B, L]
        "attention_mask": attention_mask,  # [B, L]
        "y_cls": y_cls,              # [B]
        "lengths": lengths,          # [B]
        "temporal": temporal,
    }
