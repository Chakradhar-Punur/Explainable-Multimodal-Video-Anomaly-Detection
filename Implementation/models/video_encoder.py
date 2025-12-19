# models/video_encoder.py

from pathlib import Path
from typing import Dict

import torch
from torch import nn


class PrecomputedFeatureEncoder(nn.Module):
    """
    Loads .pt features saved by scripts/extract_features.py.

    Each file is expected to be:
      - Tensor of shape (T, D) or (num_clips, D)
    We optionally project to a target_dim.
    """

    def __init__(self, feature_root: str, target_dim: int = 512):
        super().__init__()
        self.feature_root = Path(feature_root)
        self.proj = None
        self.target_dim = target_dim
        self._feat_dim = None

        # cache for speed
        self._cache: Dict[str, torch.Tensor] = {}

    @property
    def feat_dim(self):
        if self._feat_dim is None:
            raise ValueError("feat_dim not set yet – call load_features once.")
        return self._feat_dim

    def _maybe_init_proj(self, in_dim: int):
        if self.proj is None:
            if in_dim == self.target_dim:
                self.proj = nn.Identity()
            else:
                self.proj = nn.Linear(in_dim, self.target_dim)

    def load_features(self, video_id: str, device: str = "cpu") -> torch.Tensor:
        """
        video_id: e.g. 'Abuse001_x264'
        returns: features (T, target_dim) on `device`
        """
        if video_id in self._cache:
            return self._cache[video_id].to(device)

        path = self.feature_root / f"{video_id}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Feature file not found: {path}")

        feats = torch.load(path, map_location="cpu")  # (T, D) or maybe (D,)
        if feats.dim() == 1:
            feats = feats.unsqueeze(0)

        if self._feat_dim is None:
            self._feat_dim = feats.shape[-1]
            self._maybe_init_proj(self._feat_dim)

        feats = self.proj(feats)  # (T, target_dim)
        feats = feats.to(device)
        self._cache[video_id] = feats.cpu()
        return feats
