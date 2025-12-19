# models/anomaly_head.py

import torch
from torch import nn


class AnomalyHead(nn.Module):
    """
    Predicts a single anomaly score (0-1) for a video segment
    from fused video+text features.
    """

    def __init__(self, hidden_dim: int = 512):
        super().__init__()

        # We pool both along time and tokens
        self.video_pool = nn.AdaptiveAvgPool1d(1)
        self.text_pool = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, fused_video, fused_text):
        """
        fused_video: (B, Tv, H)
        fused_text:  (B, Lt, H)
        returns:
          anomaly_score: (B,)
        """
        # transpose to (B, H, T) for 1D pooling
        v = fused_video.transpose(1, 2)  # (B, H, Tv)
        t = fused_text.transpose(1, 2)   # (B, H, Lt)

        v_pooled = self.video_pool(v).squeeze(-1)  # (B, H)
        t_pooled = self.text_pool(t).squeeze(-1)   # (B, H)

        h = torch.cat([v_pooled, t_pooled], dim=-1)
        logits = self.fc(h).squeeze(-1)           # (B,)
        probs = torch.sigmoid(logits)
        return probs, logits
