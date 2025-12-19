# scripts/smoke_test.py
import yaml
import torch
from torch.utils.data import DataLoader

from utils.dataset import UCAMultimodalDataset, collate_ucamultimodal

def load_cfg(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_cfg()

    ds = UCAMultimodalDataset(
        annotations_path=cfg["paths"]["annotations_train"],
        feature_root=cfg["paths"]["feature_root"],
        tokenizer_name=cfg["text"]["model_name"],
        max_length=cfg["text"]["max_length"],
        classes=["Normal", "Anomaly"],   # binary for now
        require_features=True,
    )

    print("[INFO] Dataset size:", len(ds))
    assert len(ds) > 0, "Dataset is empty — check annotation paths or feature files."

    dl = DataLoader(ds, batch_size=2, shuffle=True, num_workers=0, collate_fn=collate_ucamultimodal)

    batch = next(iter(dl))
    print("[INFO] Batch keys:", batch.keys())
    print("[INFO] visual_feats:", batch["visual_feats"].shape)     # (B,T,D)
    print("[INFO] input_ids:", batch["input_ids"].shape)          # (B,L)
    print("[INFO] y_cls:", batch["y_cls"].shape)                  # (B,)

    # Just ensure tensors are valid
    assert batch["visual_feats"].dim() == 3
    assert batch["input_ids"].dim() == 2

    print("[OK] Smoke test passed.")

if __name__ == "__main__":
    main()
