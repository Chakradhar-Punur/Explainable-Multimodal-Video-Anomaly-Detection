import json
from pathlib import Path

VAL_IN = Path(r"D:/UCA_Project/Project/data/uca_val_annotations.json")
VAL_OUT = Path(r"D:/UCA_Project/Project/data/uca_val_annotations_with_features.json")
FEAT_DIR = Path(r"D:/UCA_Project/Project/data/features")

d = json.load(open(VAL_IN, "r", encoding="utf-8"))
items = d["annotations"] if isinstance(d, dict) and "annotations" in d else d

feat_ids = set(p.stem for p in FEAT_DIR.glob("*.pt"))

def getvid(it):
    if not isinstance(it, dict):
        return None
    return it.get("video_id") or it.get("vid") or it.get("video") or it.get("id")

kept = []
for it in items:
    vid = getvid(it)
    if vid and vid in feat_ids:
        kept.append(it)

print("val_items=", len(items), "kept=", len(kept))

# preserve same top-level structure style
out = {"annotations": kept} if isinstance(d, dict) and "annotations" in d else kept
VAL_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Wrote:", VAL_OUT)
