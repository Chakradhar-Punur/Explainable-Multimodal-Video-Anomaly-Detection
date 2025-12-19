import json
from pathlib import Path

FEATURE_DIR = Path(r"D:/UCA_Project/Project/data/features")
VAL_JSON = Path(r"D:/UCA_Project/Project/data/uca_val_annotations.json")

feat_ids = {p.stem for p in FEATURE_DIR.glob("*.pt")}

d = json.load(open(VAL_JSON, "r", encoding="utf-8"))
items = d["annotations"] if isinstance(d, dict) and "annotations" in d else d

def get_vid(it):
    if not isinstance(it, dict):
        return None
    return it.get("video_id") or it.get("vid") or it.get("video") or it.get("id")

vids = [get_vid(it) for it in items]
vids = [v for v in vids if v]

overlap = sum(1 for v in vids if v in feat_ids)

print("val_items=", len(vids))
print("feature_files=", len(feat_ids))
print("overlap=", overlap)
print("example_val_id=", vids[0] if vids else None)
print("example_feature_id=", next(iter(sorted(feat_ids))) if feat_ids else None)
