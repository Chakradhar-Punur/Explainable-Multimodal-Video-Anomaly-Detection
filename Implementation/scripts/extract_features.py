# scripts/extract_features.py

import os
import json
from pathlib import Path
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.io import read_video
from torchvision.models.video import r3d_18, R3D_18_Weights
from tqdm import tqdm
import yaml


# 🔹 Limits to keep memory usage under control
MAX_TOTAL_FRAMES = 2000       # upper cap on frames after temporal downsampling
MAX_FILE_MB = 300             # skip videos larger than this size in megabytes


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_video_model(device="cpu"):
    """
    Build a 3D CNN pretrained on Kinetics-400.
    Always moved to the requested device (CPU in your case).
    """
    weights = R3D_18_Weights.KINETICS400_V1
    model = r3d_18(weights=weights)
    model.fc = nn.Identity()  # remove classifier head
    model = model.to(device)
    model.eval()
    return model


def extract_clip_features(
    video_tensor,
    model,
    device,
    frames_per_clip=32,
    max_total_frames=MAX_TOTAL_FRAMES,
):
    """
    video_tensor: (T, H, W, C), uint8
    Returns: (num_clips, feature_dim) or None

    We downsample in time if the video is very long, to avoid huge RAM usage.
    """

    T, H, W, C = video_tensor.shape

    # If video is too short, just skip it
    if T < frames_per_clip:
        return None

    # Downsample in time if too many frames
    if T > max_total_frames:
        stride = math.ceil(T / max_total_frames)
        video_tensor = video_tensor[::stride]
        T = video_tensor.shape[0]

        if T < frames_per_clip:
            # After downsampling, too short → skip
            return None

    # (T, H, W, C) -> (T, C, H, W) -> float in [0, 1]
    video = video_tensor.permute(0, 3, 1, 2).float() / 255.0  # (T, C, H, W)

    clip_feats = []

    # Slide over time in chunks of frames_per_clip
    for start in range(0, T - frames_per_clip + 1, frames_per_clip):
        clip = video[start:start + frames_per_clip]       # (F, C, H, W)
        clip = clip.permute(1, 0, 2, 3).unsqueeze(0)      # (1, C, F, H, W)

        # Resize to (F, 112, 112)
        clip = F.interpolate(
            clip,
            size=(frames_per_clip, 112, 112),
            mode="trilinear",
            align_corners=False,
        )
        clip = clip.to(device)

        with torch.no_grad():
            feat = model(clip)  # (1, 512)
        clip_feats.append(feat.cpu())

    if not clip_feats:
        return None

    feats = torch.cat(clip_feats, dim=0)  # (num_clips, 512)
    return feats


def build_video_index(video_root: Path):
    """
    Scan all .mp4 files under video_root and build a mapping:
      stem (filename without .mp4) -> relative path from video_root
    """
    index = {}
    for root, _, files in os.walk(video_root):
        for fname in files:
            if not fname.lower().endswith(".mp4"):
                continue
            full_path = Path(root) / fname
            rel_path = full_path.relative_to(video_root)
            stem = Path(fname).stem  # e.g., "Abuse001_x264"
            index[stem] = rel_path
    print(f"[INFO] Indexed {len(index)} video files under {video_root}")
    return index


def main():
    cfg = load_config()

    # ---- DEVICE HANDLING (force/fallback to CPU) --------------------------
    requested_device = cfg.get("device", "cpu")
    device = requested_device

    if requested_device != "cpu" and not torch.cuda.is_available():
        print(
            f"[WARN] Config requested device='{requested_device}' "
            f"but CUDA is not available. Falling back to CPU."
        )
        device = "cpu"

    print(f"[INFO] Using device: {device}")

    frames_per_clip = cfg["video"]["frames_per_clip"]

    ann_train = cfg["paths"]["annotations_train"]
    video_root = Path(cfg["paths"]["video_root"])
    feature_root = Path(cfg["paths"]["feature_root"])
    feature_root.mkdir(parents=True, exist_ok=True)

    # Build an index of all available videos under video_root
    video_index = build_video_index(video_root)

    model = build_video_model(device=device)

    with open(ann_train, "r") as f:
        annotations = json.load(f)

    seen_videos = set()
    missing_videos = 0

    for item in tqdm(annotations, desc="Extracting features"):
        vid = item["video_id"]          # e.g., "Abuse001_x264"

        # Use video_id to look up the actual relative path
        if vid not in video_index:
            # As a fallback, try using the stem of video_path if present
            vpath_field = item.get("video_path", "")
            stem = Path(vpath_field).stem
            if stem in video_index:
                rel_path = video_index[stem]
            else:
                missing_videos += 1
                if missing_videos <= 20:
                    print(
                        f"[WARN] Could not find video for "
                        f"id='{vid}' (or stem='{stem}') in {video_root}"
                    )
                continue
        else:
            rel_path = video_index[vid]

        # Avoid reprocessing the same video multiple times
        if vid in seen_videos:
            continue
        seen_videos.add(vid)

        vpath = video_root / rel_path

        out_path = feature_root / f"{vid}.pt"
        if out_path.exists():
            # Already extracted for this video
            continue

        if not vpath.exists():
            print(f"[WARN] Video file not found on disk: {vpath}")
            continue

        # 🔹 Skip extremely large files (they tend to kill RAM)
        size_mb = vpath.stat().st_size / (1024 ** 2)
        if size_mb > MAX_FILE_MB:
            print(
                f"[WARN] Skipping {vpath} "
                f"({size_mb:.1f} MB > {MAX_FILE_MB} MB limit)"
            )
            continue

        # ---- SAFE VIDEO LOADING ------------------------------------------
        try:
            video, _, _ = read_video(str(vpath), output_format="THWC")  # (T, H, W, C)
        except Exception as e:
            print(f"[ERROR] Failed to read {vpath}: {e}. Skipping this video.")
            continue

        # ---- FEATURE EXTRACTION WITH EXTRA SAFETY ------------------------
        try:
            feats = extract_clip_features(
                video, model, device, frames_per_clip=frames_per_clip
            )
        except RuntimeError as e:
            # Catch potential out-of-memory inside PyTorch
            print(f"[ERROR] Memory error when processing {vpath}: {e}. Skipping.")
            continue

        if feats is None:
            print(f"[WARN] Not enough usable frames in {vpath}")
            continue

        torch.save(feats, out_path)

    print(f"Feature extraction done. Processed {len(seen_videos)} videos. Missing: {missing_videos}")


if __name__ == "__main__":
    main()
