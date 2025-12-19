# scripts/check_val_features_split.py
import json
from pathlib import Path

VAL_JSON = Path(r"D:/UCA_Project/Project/data/uca_val_annotations_with_features_split.json")
FEAT_DIR = Path(r"D:/UCA_Project/Project/data/features")

def get_vid(it: dict):
    return it.get("video_id") or it.get("vid") or it.get("video") or it.get("id")

def main():
    items = json.load(open(VAL_JSON, "r", encoding="utf-8"))
    vids = []
    for it in items:
        if isinstance(it, dict):
            v = get_vid(it)
            if v:
                vids.append(v)

    unique_vids = sorted(set(vids))
    with_feat = sum(1 for v in unique_vids if (FEAT_DIR / f"{v}.pt").exists())
    missing = len(unique_vids) - with_feat

    print("val_items=", len(items))
    print("val_unique_videos=", len(unique_vids))
    print("videos_with_features=", with_feat)
    print("missing_features=", missing)
    if unique_vids:
        print("example_val_id=", unique_vids[0])

if __name__ == "__main__":
    main()
