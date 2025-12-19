# scripts/make_feature_based_split.py
import json
import random
from pathlib import Path

SEED = 42
VAL_VIDEO_FRACTION = 0.15  # 15% of videos go to val (change to 0.10 if you want)

FEATURE_DIR = Path(r"D:/UCA_Project/Project/data/features")
TRAIN_ANN_IN = Path(r"D:/UCA_Project/Project/data/uca_train_annotations.json")

TRAIN_ANN_OUT = Path(r"D:/UCA_Project/Project/data/uca_train_annotations_with_features_split.json")
VAL_ANN_OUT   = Path(r"D:/UCA_Project/Project/data/uca_val_annotations_with_features_split.json")


def get_vid(it):
    if not isinstance(it, dict):
        return None
    return it.get("video_id") or it.get("vid") or it.get("video") or it.get("id")


def main():
    random.seed(SEED)

    # feature video ids
    feat_ids = sorted({p.stem for p in FEATURE_DIR.glob("*.pt")})
    feat_set = set(feat_ids)
    print("feature_videos =", len(feat_ids))

    # load training annotations
    d = json.load(open(TRAIN_ANN_IN, "r", encoding="utf-8"))
    items = d["annotations"] if isinstance(d, dict) and "annotations" in d else d
    print("train_ann_items =", len(items), "top_level_type =", type(d).__name__)

    # keep only annotation items whose video has features
    kept = []
    bad = 0
    for it in items:
        vid = get_vid(it)
        if not vid:
            bad += 1
            continue
        if vid in feat_set:
            kept.append(it)

    print("kept_items_with_features =", len(kept), "missing_video_id =", bad)

    # split by VIDEO (not by annotation line)
    vids_in_kept = sorted({get_vid(it) for it in kept})
    random.shuffle(vids_in_kept)

    n_val = max(1, int(len(vids_in_kept) * VAL_VIDEO_FRACTION))
    val_vids = set(vids_in_kept[:n_val])
    train_vids = set(vids_in_kept[n_val:])

    train_items = [it for it in kept if get_vid(it) in train_vids]
    val_items   = [it for it in kept if get_vid(it) in val_vids]

    print("train_videos =", len(train_vids), "val_videos =", len(val_vids))
    print("train_items  =", len(train_items), "val_items  =", len(val_items))

    # write as LIST (same style as your current val file type=list)
    TRAIN_ANN_OUT.write_text(json.dumps(train_items, indent=2), encoding="utf-8")
    VAL_ANN_OUT.write_text(json.dumps(val_items, indent=2), encoding="utf-8")
    print("Wrote:")
    print(" -", TRAIN_ANN_OUT)
    print(" -", VAL_ANN_OUT)


if __name__ == "__main__":
    main()
