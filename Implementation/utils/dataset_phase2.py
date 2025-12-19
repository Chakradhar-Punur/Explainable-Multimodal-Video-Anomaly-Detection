# utils/dataset_phase2.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from transformers import AutoTokenizer


def _extract_fields(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    EDIT ONLY THIS if your annotation JSON uses different keys.

    Expected fields returned:
      - text: str
      - feature_path: str (relative or absolute path to .npy/.pt features)
      - start_time: float (seconds)
      - end_time: float (seconds)
      - duration: float (seconds)  (full video duration)
      - label: int (0 normal / 1 anomaly)  [optional, will infer if missing]
    """
    # Common possibilities:
    text = item.get("text") or item.get("sentence") or item.get("caption") or ""
    feature_path = item.get("feature_path") or item.get("feat_path") or item.get("features")

    start_time = item.get("start_time")
    end_time = item.get("end_time")
    duration = item.get("duration")

    # Sometimes keys are "start"/"end"
    if start_time is None:
        start_time = item.get("start")
    if end_time is None:
        end_time = item.get("end")

    # label can be inferred: if start/end exist -> anomaly
    label = item.get("label")
    if label is None:
        label = 1 if (start_time is not None and end_time is not None) else 0

    return {
        "text": text,
        "feature_path": feature_path,
        "start_time": float(start_time) if start_time is not None else None,
        "end_time": float(end_time) if end_time is not None else None,
        "duration": float(duration) if duration is not None else None,
        "label": int(label),
    }


class UCAPhase2Dataset(Dataset):
    """
    Produces:
      visual_feats: (T, D) float32
      input_ids, attention_mask: tokenized text
      y_cls: 0/1
      seg_start, seg_end: indices in [0..T-1] (for anomaly samples)
      frame_label: (T,) 0/1 (frames inside segment)
      start_label: (T,) 0/1 (one-hot at seg_start)
      end_label: (T,) 0/1 (one-hot at seg_end)
    """

    def __init__(
        self,
        annotations_path: str,
        feature_root: str,
        tokenizer_name: str = "distilbert-base-uncased",
        max_length: int = 64,
        require_duration: bool = True,
    ):
        self.annotations_path = Path(annotations_path)
        self.feature_root = Path(feature_root)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = int(max_length)
        self.require_duration = bool(require_duration)

        raw = json.loads(self.annotations_path.read_text(encoding="utf-8"))

        # raw could be dict with "data" key or a list
        if isinstance(raw, dict) and "data" in raw:
            raw = raw["data"]
        if not isinstance(raw, list):
            raise ValueError("Phase2 annotations JSON must be a list (or dict with 'data' list).")

        self.items: List[Dict[str, Any]] = []
        for it in raw:
            f = _extract_fields(it)
            if not f["feature_path"]:
                continue
            if self.require_duration and f["duration"] is None:
                # If you don't have duration in JSON, set require_duration=False and it will approximate.
                continue
            self.items.append(f)

    def __len__(self) -> int:
        return len(self.items)

    def _load_visual(self, feature_path: str) -> torch.Tensor:
        p = Path(feature_path)
        if not p.is_absolute():
            p = (self.feature_root / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Feature not found: {p}")

        # Support .npy or .pt
        if p.suffix.lower() == ".npy":
            arr = np.load(str(p))
            return torch.from_numpy(arr).float()
        obj = torch.load(str(p), map_location="cpu")
        if torch.is_tensor(obj):
            return obj.float()
        if isinstance(obj, np.ndarray):
            return torch.from_numpy(obj).float()
        raise ValueError(f"Unsupported feature format in: {p}")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        it = self.items[idx]
        text = it["text"]

        tok = self.tokenizer(
            text,
            truncation=True,
            padding=False,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].squeeze(0)
        attention_mask = tok["attention_mask"].squeeze(0)

        visual = self._load_visual(it["feature_path"])
        # ensure shape (T,D)
        if visual.ndim == 1:
            visual = visual.unsqueeze(0)
        if visual.ndim != 2:
            raise ValueError(f"visual_feats must be 2D (T,D). Got: {tuple(visual.shape)}")

        T = int(visual.shape[0])
        y_cls = int(it["label"])

        # If normal sample: make empty labels
        frame_label = torch.zeros(T, dtype=torch.float32)
        start_label = torch.zeros(T, dtype=torch.float32)
        end_label = torch.zeros(T, dtype=torch.float32)
        seg_start, seg_end = 0, 0

        if y_cls == 1 and it["start_time"] is not None and it["end_time"] is not None:
            dur = float(it["duration"]) if it["duration"] is not None else float(T)  # fallback
            # map seconds -> indices
            s = int(round((float(it["start_time"]) / max(dur, 1e-6)) * (T - 1)))
            e = int(round((float(it["end_time"]) / max(dur, 1e-6)) * (T - 1)))
            s = max(0, min(T - 1, s))
            e = max(0, min(T - 1, e))
            if e < s:
                s, e = e, s
            seg_start, seg_end = s, e

            frame_label[s : e + 1] = 1.0
            start_label[s] = 1.0
            end_label[e] = 1.0

        return {
            "visual_feats": visual,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "y_cls": torch.tensor(y_cls, dtype=torch.long),
            "seg_start": torch.tensor(seg_start, dtype=torch.long),
            "seg_end": torch.tensor(seg_end, dtype=torch.long),
            "frame_label": frame_label,
            "start_label": start_label,
            "end_label": end_label,
        }


def collate_phase2(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    # pad visual to max T, pad tokens to max L
    B = len(batch)
    T_max = max(int(x["visual_feats"].shape[0]) for x in batch)
    D = int(batch[0]["visual_feats"].shape[1])

    L_max = max(int(x["input_ids"].shape[0]) for x in batch)

    visual_feats = torch.zeros(B, T_max, D, dtype=torch.float32)
    visual_mask = torch.zeros(B, T_max, dtype=torch.bool)

    input_ids = torch.zeros(B, L_max, dtype=torch.long)
    attention_mask = torch.zeros(B, L_max, dtype=torch.long)

    frame_label = torch.zeros(B, T_max, dtype=torch.float32)
    start_label = torch.zeros(B, T_max, dtype=torch.float32)
    end_label = torch.zeros(B, T_max, dtype=torch.float32)

    y_cls = torch.zeros(B, dtype=torch.long)
    seg_start = torch.zeros(B, dtype=torch.long)
    seg_end = torch.zeros(B, dtype=torch.long)

    for i, x in enumerate(batch):
        v = x["visual_feats"]
        t = int(v.shape[0])
        visual_feats[i, :t] = v
        visual_mask[i, :t] = True

        ids = x["input_ids"]
        am = x["attention_mask"]
        l = int(ids.shape[0])
        input_ids[i, :l] = ids
        attention_mask[i, :l] = am

        frame_label[i, :t] = x["frame_label"]
        start_label[i, :t] = x["start_label"]
        end_label[i, :t] = x["end_label"]

        y_cls[i] = x["y_cls"]
        seg_start[i] = x["seg_start"]
        seg_end[i] = x["seg_end"]

    return {
        "visual_feats": visual_feats,
        "visual_mask": visual_mask,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "frame_label": frame_label,
        "start_label": start_label,
        "end_label": end_label,
        "y_cls": y_cls,
        "seg_start": seg_start,
        "seg_end": seg_end,
    }
