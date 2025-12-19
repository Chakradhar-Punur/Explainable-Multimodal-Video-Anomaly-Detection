# models/mdm_model.py
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class MDMModel(nn.Module):
    """
    Multimodal Deep Model (MDM)
    ---------------------------------
    Inputs:
      - visual_feats: (B, T, Dv)   pre-extracted video clip features
      - visual_mask: (B, T) or None
      - input_ids:   (B, L)
      - attention_mask: (B, L)

    Outputs:
      - logits: (B, 2)  [Normal, Anomaly]
      - cross_attn: optional (B, H, T, L) when return_attn=True
    """

    def __init__(self, cfg: dict):
        super().__init__()

        # -------------------------
        # SAFE config reads with defaults
        # -------------------------
        video_cfg = cfg.get("video", {}) if isinstance(cfg, dict) else {}
        fusion_cfg = cfg.get("fusion", {}) if isinstance(cfg, dict) else {}
        text_cfg = cfg.get("text", {}) if isinstance(cfg, dict) else {}
        anomaly_cfg = cfg.get("anomaly", {}) if isinstance(cfg, dict) else {}

        video_feat_dim = int(video_cfg.get("feature_dim", 512))     # default 512
        hidden_dim     = int(fusion_cfg.get("hidden_dim", 512))     # default 512
        num_heads      = int(fusion_cfg.get("num_heads", 4))        # default 4

        text_model_name = str(text_cfg.get("model_name", "distilbert-base-uncased"))

        anomaly_hidden  = int(anomaly_cfg.get("hidden_dim", 256))   # default 256

        # -------------------------
        # Text Encoder (Frozen)
        # -------------------------
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        # If cfg["text"]["embed_dim"] is missing, infer from the model
        inferred_text_dim = int(getattr(self.text_encoder.config, "hidden_size", 768))
        text_embed_dim = int(text_cfg.get("embed_dim", inferred_text_dim))  # default inferred

        # -------------------------
        # Projection Layers
        # -------------------------
        self.video_proj = nn.Linear(video_feat_dim, hidden_dim)
        self.text_proj  = nn.Linear(text_embed_dim, hidden_dim)

        # -------------------------
        # Cross-Attention (Video ← Text)
        # -------------------------
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # -------------------------
        # Classification Head
        # -------------------------
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, anomaly_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(anomaly_hidden, 2)  # binary
        )

    def forward(
        self,
        visual_feats: torch.Tensor,
        visual_mask: torch.Tensor | None,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attn: bool = False,
        # ---- optional ablation flags (DO NOT break existing calls) ----
        ablate_text: bool = False,
        ablate_video: bool = False,
        ablate_cross_attn: bool = False,
    ):
        """
        Backward compatible: existing scripts can call exactly as before.

        Ablations (optional):
          - ablate_text=True: zero out text features (keeps shapes valid)
          - ablate_video=True: zero out video features (keeps shapes valid)
          - ablate_cross_attn=True: bypass cross-attn and classify pooled video proj
        """

        # -------------------------
        # Encode text
        # -------------------------
        text_out = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        text_feats = text_out.last_hidden_state  # (B, L, text_dim)

        # -------------------------
        # Project to shared space
        # -------------------------
        v = self.video_proj(visual_feats)  # (B, T, H)
        t = self.text_proj(text_feats)     # (B, L, H)

        # Apply ablation (safe: keep correct shapes)
        if ablate_video:
            v = torch.zeros_like(v)
        if ablate_text:
            t = torch.zeros_like(t)

        # -------------------------
        # Cross-Attention (optional bypass)
        # -------------------------
        attn_weights = None

        if ablate_cross_attn:
            # No cross-attn: just use projected video features
            attn_out = v
        else:
            # Query = video, Key/Value = text
            # key_padding_mask: True = ignore position
            # If we ablate_text we should NOT mask everything (can produce NaNs).
            if attention_mask is None:
                key_padding_mask = None
            else:
                key_padding_mask = ~attention_mask.bool()

            if ablate_text:
                # keep all tokens "unmasked" so attention remains numerically stable
                key_padding_mask = None

            attn_out, attn_weights = self.cross_attn(
                query=v,
                key=t,
                value=t,
                key_padding_mask=key_padding_mask,
                need_weights=return_attn,
                average_attn_weights=False
            )

        # -------------------------
        # Masked Temporal Pooling
        # -------------------------
        if visual_mask is not None:
            mask = visual_mask.unsqueeze(-1).float()  # (B, T, 1)
            attn_out = attn_out * mask
            pooled = attn_out.sum(dim=1) / (mask.sum(dim=1) + 1e-8)
        else:
            pooled = attn_out.mean(dim=1)

        # -------------------------
        # Classification
        # -------------------------
        logits = self.classifier(pooled)  # (B, 2)

        if return_attn:
            return {
                "logits": logits,
                "cross_attn": attn_weights,  # None if ablate_cross_attn=True
            }

        return {"logits": logits}
