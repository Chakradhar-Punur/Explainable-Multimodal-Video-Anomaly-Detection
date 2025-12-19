import json
from pathlib import Path

feat = Path(r"D:/UCA_Project/Project/data/features")
val_path = Path(r"D:/UCA_Project/Project/data/uca_val_annotations_with_features_split.json")

items = json.load(open(val_path, "r", encoding="utf-8"))

def getvid(it):
    if not isinstance(it, dict):
        return None
    return it.get("video_id") or it.get("vid") or it.get("video") or it.get("id")

vids = set()
for it in items:
    v = getvid(it)
    if v:
        vids.add(v)

ok = sum(1 for v in vids if (feat / f"{v}.pt").exists())

print("val_items=", len(items))
print("val_unique_videos=", len(vids))
print("videos_with_features=", ok)
