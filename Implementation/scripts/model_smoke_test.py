# scripts/model_smoke_test.py

import torch
from torch import nn
from torch.utils.data import DataLoader

from utils.dataset import UCAMultimodalDataset, collate_ucamultimodal
from utils.explainability import compute_feature_saliency


# ------------------------------------------------------------------
# Minimal Multimodal Model (Smoke-Test Only)
# ------------------------------------------------------------------
class DummyMultimodalModel(nn.Module):
    """
    This is NOT the final model.
    It only checks that:
    - visual features
    - text tokens
    - masks
    flow correctly through the pipeline
    """

    def __init__(self, visual_dim=512, text_dim=768, num_classes=2):
        super().__init__()
        self.visual_proj = nn.Linear(visual_dim, 256)
        self.text_proj = nn.Linear(text_dim, 256)
        self.classifier = nn.Linear(256, num_classes)

    def forward(
        self,
        visual_feats,
        visual_mask=None,
        input_ids=None,
        attention_mask=None,
        return_attn=False,
    ):
        # visual_feats: (B, T, D)
        v = self.visual_proj(visual_feats)  # (B, T, 256)
        v = v.mean(dim=1)                   # temporal pooling → (B, 256)

        logits = self.classifier(v)         # (B, 2)

        out = {"logits": logits}

        if return_attn:
            # fake cross-attention for explainability wiring test
            B, T, _ = visual_feats.shape
            L = input_ids.shape[1]
            out["cross_attn"] = torch.rand(B, 1, T, L)

        return out


# ------------------------------------------------------------------
# Smoke Test
# ------------------------------------------------------------------
def main():
    dataset = UCAMultimodalDataset(
        annotations_path="data/uca_train_annotations.json",
        feature_root="data/features",
        max_length=64,
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=collate_ucamultimodal,
    )

    batch = next(iter(loader))

    model = DummyMultimodalModel()
    model.eval()

    with torch.no_grad():
        out = model(
            visual_feats=batch["visual_feats"],
            visual_mask=batch["visual_mask"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_attn=True,
        )

    print("[INFO] logits shape:", out["logits"].shape)
    print("[INFO] cross_attn shape:", out["cross_attn"].shape)

    # ---- Explainability sanity check ----
    saliency = compute_feature_saliency(model, batch)
    print("[INFO] saliency shape:", saliency.shape)

    print("[OK] Model smoke test passed.")


if __name__ == "__main__":
    main()
