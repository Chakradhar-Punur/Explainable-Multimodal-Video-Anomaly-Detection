# utils/explainability.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class ExplainabilityOutputs:
    # token->clip alignment map (B, T, L) after averaging heads
    token_clip_alignment: Optional[torch.Tensor] = None
    # saliency over clips (B, T) based on gradient*input (feature-level Grad-CAM style)
    clip_saliency: Optional[torch.Tensor] = None
    # raw attention if available (B, H, T, L)
    raw_cross_attn: Optional[torch.Tensor] = None


def compute_feature_saliency(
    model,
    batch: Dict[str, torch.Tensor],
    target_class: Optional[int] = None,
) -> torch.Tensor:
    """
    Feature-level saliency for precomputed clip features.

    Returns: saliency (B, T)
    - Uses gradient * input aggregated over feature dim.
    - Works even without a CNN backbone (since you have precomputed features).
    """
    model.eval()

    visual_feats = batch["visual_feats"].detach().clone().requires_grad_(True)  # (B, T, D)
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    visual_mask = batch.get("visual_mask", None)

    # Forward: your model should accept these names (adjust if different)
    out = model(
        visual_feats=visual_feats,
        visual_mask=visual_mask,
        input_ids=input_ids,
        attention_mask=attention_mask,
        return_attn=False,
    )

    # Expect logits shape (B, C) for anomaly classification
    logits = out["logits"] if isinstance(out, dict) and "logits" in out else out
    if logits.dim() != 2:
        raise ValueError("Expected logits of shape (B, C) for saliency computation.")

    if target_class is None:
        # Use predicted class per sample
        target = logits.argmax(dim=1)  # (B,)
    else:
        target = torch.full((logits.shape[0],), int(target_class), device=logits.device, dtype=torch.long)

    score = logits.gather(1, target.unsqueeze(1)).sum()  # scalar
    model.zero_grad(set_to_none=True)
    score.backward()

    grads = visual_feats.grad  # (B, T, D)
    if grads is None:
        raise RuntimeError("No gradients found. Ensure visual_feats requires_grad=True and forward uses it.")

    # gradient * input, then sum over D => (B, T)
    sal = (grads * visual_feats).sum(dim=-1).abs()

    if visual_mask is not None:
        sal = sal.masked_fill(~visual_mask, 0.0)

    # normalize per sample to 0..1
    sal = sal / (sal.max(dim=1, keepdim=True).values + 1e-8)
    return sal


def extract_token_clip_alignment(cross_attn: torch.Tensor, visual_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    cross_attn: (B, H, T, L) or (B, T, L)
    returns: (B, T, L) normalized

    T = number of clip tokens (time clips)
    L = number of text tokens
    """
    if cross_attn.dim() == 4:
        attn = cross_attn.mean(dim=1)  # average heads => (B, T, L)
    elif cross_attn.dim() == 3:
        attn = cross_attn
    else:
        raise ValueError("cross_attn must be (B,H,T,L) or (B,T,L)")

    if visual_mask is not None:
        # mask invalid clips
        attn = attn.masked_fill(~visual_mask.unsqueeze(-1), 0.0)

    # Normalize over T for each token (so for each token, distribution over time sums to 1)
    denom = attn.sum(dim=1, keepdim=True) + 1e-8
    attn_norm = attn / denom
    return attn_norm


@torch.no_grad()
def run_explainability(
    model,
    batch: Dict[str, torch.Tensor],
) -> ExplainabilityOutputs:
    """
    Produces:
    - token<->clip alignment from cross-attention
    - saliency over clips (requires gradients, computed separately)
    """
    model.eval()
    visual_feats = batch["visual_feats"]
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    visual_mask = batch.get("visual_mask", None)

    # Ask model to return attention weights from fusion
    out = model(
        visual_feats=visual_feats,
        visual_mask=visual_mask,
        input_ids=input_ids,
        attention_mask=attention_mask,
        return_attn=True,
    )

    # Expect cross_attn in output dict
    cross_attn = None
    logits = None
    if isinstance(out, dict):
        logits = out.get("logits", None)
        cross_attn = out.get("cross_attn", None)

    expl = ExplainabilityOutputs()

    if cross_attn is not None:
        expl.raw_cross_attn = cross_attn
        expl.token_clip_alignment = extract_token_clip_alignment(cross_attn, visual_mask=visual_mask)

    # saliency requires gradients => call compute_feature_saliency separately
    return expl
