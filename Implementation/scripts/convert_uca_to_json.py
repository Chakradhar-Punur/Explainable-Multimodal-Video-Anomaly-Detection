# scripts/convert_uca_to_json.py

import json
from pathlib import Path

# ------------------------------------------------------
#  PATHS TO THE ORIGINAL UCA JSON FILES YOU DOWNLOADED
# ------------------------------------------------------
# These should match the files you see in "data/UCA datasets"
# (the ones you showed: UCFCrime_Train, UCFCrime_Val)

TRAIN_JSON = "data/UCA datasets/UCFCrime_Train.json"
VAL_JSON   = "data/UCA datasets/UCFCrime_Val.json"

# Output files (DO NOT change – other code expects these)
OUT_TRAIN_JSON = "data/uca_train_annotations.json"
OUT_VAL_JSON   = "data/uca_val_annotations.json"


def load_split(json_path: str, default_label: int = 1):
    """
    Convert the official UCA JSON format into a flat list of records.

    Official format (per README):
        {
          "VideoName": {
            "duration": xx.xx,
            "timestamps": [
                [start1, end1],
                [start2, end2],
                ...
            ],
            "sentences": [
                "event description 1",
                "event description 2",
                ...
            ]
          },
          ...
        }

    We convert this into one record per (video, segment, sentence).
    """
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find JSON file: {path}\n"
            f"Make sure the path in TRAIN_JSON / VAL_JSON is correct."
        )

    print(f"[INFO] Loading {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = []
    num_videos = 0
    num_segments = 0

    for video_name, info in data.items():
        num_videos += 1

        # Basic sanity checks
        timestamps = info.get("timestamps", [])
        sentences = info.get("sentences", [])
        if len(timestamps) != len(sentences):
            print(
                f"[WARN] Video '{video_name}' has "
                f"{len(timestamps)} timestamps but {len(sentences)} sentences. "
                f"Will only use the min length."
            )

        for ts, sent in zip(timestamps, sentences):
            if not isinstance(ts, (list, tuple)) or len(ts) != 2:
                print(f"[WARN] Bad timestamp for video '{video_name}': {ts}")
                continue

            start, end = ts
            rec = {
                "video_id": video_name,
                # We assume videos are stored as <VideoName>.mp4 under data/videos/
                "video_path": f"{video_name}.mp4",
                "caption": str(sent),
                "start_time": float(start),
                "end_time": float(end),
                # For now, we set label = 1 (anomalous) for all.
                # We can refine this later using extra label files if needed.
                "label": int(default_label),
            }
            records.append(rec)
            num_segments += 1

    print(
        f"[INFO] Parsed {num_videos} videos and {num_segments} segments "
        f"from {path.name}"
    )
    return records


def main():
    # ----- TRAIN SPLIT -----
    train_records = load_split(TRAIN_JSON, default_label=1)

    # ----- VAL SPLIT -----
    val_records = load_split(VAL_JSON, default_label=1)

    # Make sure data/ exists
    Path(OUT_TRAIN_JSON).parent.mkdir(parents=True, exist_ok=True)

    # Save our flattened JSON files
    with open(OUT_TRAIN_JSON, "w", encoding="utf-8") as f:
        json.dump(train_records, f, indent=2)

    with open(OUT_VAL_JSON, "w", encoding="utf-8") as f:
        json.dump(val_records, f, indent=2)

    print(f"[OK] Wrote {len(train_records)} records to {OUT_TRAIN_JSON}")
    print(f"[OK] Wrote {len(val_records)} records to {OUT_VAL_JSON}")


if __name__ == "__main__":
    main()
