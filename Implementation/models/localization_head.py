# models/localization_head.py

import torch
from torch import nn


class TemporalLocalizationHead(nn.Module):
    """
    Predicts start/end scores for each video clip.

    Input: fused_video (B, Tv, H)
    Output:
      start_logits: (B, Tv)
      end_logits:   (B, Tv)
    """

    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_dim, 2, kernel_size=1),
        )

    def forward(self, fused_video):
        x = fused_video.transpose(1, 2)  # (B, H, Tv)
        out = self.conv(x)               # (B, 2, Tv)
        start_logits = out[:, 0]         # (B, Tv)
        end_logits = out[:, 1]           # (B, Tv)
        return start_logits, end_logits
