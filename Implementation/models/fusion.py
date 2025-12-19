# models/fusion.py

import torch
from torch import nn


class CrossModalFusion(nn.Module):
    """
    Simple cross-modal fusion:
      - project video + text to common dim
      - run multi-head attention where:
          * queries = text tokens
          * keys/values = video clips
      - returns:
          fused_text_tokens, fused_video_clips, attn_weights
    """

    def __init__(self, video_dim: int, text_dim: int, hidden_dim: int = 512, num_heads: int = 8):
        super().__init__()
        self.video_proj = nn.Linear(video_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.video_ln = nn.LayerNorm(hidden_dim)
        self.text_ln = nn.LayerNorm(hidden_dim)

    def forward(self, video_seq, text_tokens, text_mask=None):
        """
        video_seq:  (B, Tv, Dv)
        text_tokens:(B, Lt, Dt)
        text_mask:  (B, Lt) 1=keep, 0=pad  (standard transformers mask)

        returns:
          fused_text:  (B, Lt, H)
          fused_video:(B, Tv, H)
          attn_weights: (B, Lt, Tv)
        """
        B, Tv, _ = video_seq.shape
        _, Lt, _ = text_tokens.shape

        v = self.video_proj(video_seq)  # (B, Tv, H)
        t = self.text_proj(text_tokens) # (B, Lt, H)

        # MultiheadAttention expects mask where True = ignore
        if text_mask is not None:
            # attention over text queries; padding in queries is okay,
            # we mainly need a key padding mask for video (none here).
            key_padding_mask = None
        else:
            key_padding_mask = None

        # Q = text, K/V = video
        # cross_attn returns (B, Lt, H), attn (B, Lt, Tv)
        fused_text, attn = self.cross_attn(
            query=t,
            key=v,
            value=v,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )

        fused_text = self.text_ln(fused_text + t)

        # We can also aggregate attended video features per clip by using
        # attention weights transposed.
        # Here we just project video and keep it:
        fused_video = self.video_ln(v)

        # attn shape from MultiheadAttention: (B, num_heads, Lt, Tv)
        # average over heads for explainability
        attn_mean = attn.mean(dim=1)  # (B, Lt, Tv)

        return fused_text, fused_video, attn_mean
