# models/model.py

from dataclasses import dataclass
from typing import List, Dict, Any

import torch
from torch import nn

from .text_encoder import DistilBertTextEncoder
from .video_encoder import PrecomputedFeatureEncoder
from .fusion import CrossModalFusion
from .anomaly_head import AnomalyHead
from .localization_head import TemporalLocalizationHead


@dataclass
class ModelConfig:
    feature_root: str
    device: str = "cpu"
    text_max_len: int = 64
    hidden_dim: int = 512
    num_heads: int = 8


class MultimodalAnomalyModel(nn.Module):
    """
    High-level model that:
      1) loads precomputed video features
      2) encodes captions with DistilBERT
      3) fuses video+text via cross-modal attention
      4) outputs:
           - anomaly score (0-1)
           - temporal start/end logits
           - attention maps for explainability
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # init text encoder
        self.text_encoder = DistilBertTextEncoder(max_length=cfg.text_max_len)

        # init video encoder (feature loader)
        # we’ll create this lazily in `build_with_dim` once we know feature dim.
        self.video_encoder = PrecomputedFeatureEncoder(
            feature_root=cfg.feature_root,
            target_dim=cfg.hidden_dim,
        )

        self.fusion = CrossModalFusion(
            video_dim=cfg.hidden_dim,
            text_dim=self.text_encoder.hidden_size,
            hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
        )

        self.anomaly_head = AnomalyHead(hidden_dim=cfg.hidden_dim)
        self.loc_head = TemporalLocalizationHead(hidden_dim=cfg.hidden_dim)

        self.to(cfg.device)

    def forward(self, batch: Dict[str, Any]):
        """
        batch:
          {
            "video_id": list[str],
            "caption": list[str],
          }
        """
        device = self.cfg.device

        video_ids: List[str] = batch["video_id"]
        captions: List[str] = batch["caption"]

        # 1) load video features, pad to same length in batch
        video_seqs = []
        lengths = []
        for vid in video_ids:
            feats = self.video_encoder.load_features(vid, device=device)  # (T, H)
            video_seqs.append(feats)
            lengths.append(feats.shape[0])

        max_T = max(lengths)
        padded = []
        for seq in video_seqs:
            T, D = seq.shape
            if T < max_T:
                pad = torch.zeros((max_T - T, D), device=device)
                seq = torch.cat([seq, pad], dim=0)
            padded.append(seq)
        video_tensor = torch.stack(padded, dim=0)  # (B, Tv, H)

        # 2) encode text
        token_embeds, sent_embeds, attn_mask = self.text_encoder(captions)
        token_embeds = token_embeds.to(device)
        attn_mask = attn_mask.to(device)

        # 3) fuse
        fused_text, fused_video, attn = self.fusion(
            video_seq=video_tensor,
            text_tokens=token_embeds,
            text_mask=attn_mask,
        )

        # 4) anomaly score
        anomaly_probs, anomaly_logits = self.anomaly_head(fused_video, fused_text)

        # 5) temporal localization
        start_logits, end_logits = self.loc_head(fused_video)

        return {
            "anomaly_probs": anomaly_probs,
            "anomaly_logits": anomaly_logits,
            "start_logits": start_logits,
            "end_logits": end_logits,
            "attn": attn,                    # (B, Lt, Tv) – for explanations
            "video_features": video_tensor,  # for Grad-CAM if needed
            "text_tokens": token_embeds,
            "text_mask": attn_mask,
        }
