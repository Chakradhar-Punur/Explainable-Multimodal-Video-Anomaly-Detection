import yaml
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils.dataset import UCAMultimodalDataset
from models.model import MultimodalSurveillanceModel
from utils.explainability import compute_temporal_gradcam
from train import collate_fn, load_config


def main():
    cfg = load_config()
    device = cfg["device"]
    paths = cfg["paths"]

    val_ds = UCAMultimodalDataset(
        annotation_file=paths["annotations_val"],
        feature_root=paths["feature_root"],
        tokenizer_model=cfg["text"]["model_name"],
        max_length=cfg["text"]["max_length"]
    )

    loader = DataLoader(val_ds, batch_size=1, shuffle=True, collate_fn=collate_fn)

    model = MultimodalSurveillanceModel(
        video_input_dim=cfg["video"]["feature_dim"],
        proj_dim=cfg["fusion"]["hidden_dim"],
        text_model=cfg["text"]["model_name"],
        num_heads=cfg["fusion"]["num_heads"]
    ).to(device)

    ckpt = Path("checkpoints") / "best_model.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device))

    # Take a few samples and visualize temporal Grad-CAM
    for i, batch in enumerate(loader):
        if i >= 3:  # visualize first 3
            break

        video = batch["video"]            # (1, T, D)
        input_ids = batch["input_ids"]    # (1, L)
        attention_mask = batch["attention_mask"]
        caption = "[caption hidden in JSON]"  # you can re-read it if needed

        cam = compute_temporal_gradcam(
            model, video, input_ids, attention_mask, device=device
        )

        plt.figure(figsize=(10, 3))
        plt.title(f"Temporal Grad-CAM (sample {i})")
        plt.plot(cam.numpy())
        plt.xlabel("Time (clip index)")
        plt.ylabel("Importance")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
