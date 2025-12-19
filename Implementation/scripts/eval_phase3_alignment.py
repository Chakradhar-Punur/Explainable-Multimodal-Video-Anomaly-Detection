# scripts/eval_phase3_alignment.py
import argparse, json
from pathlib import Path
import numpy as np

def seg_iou(a0, a1, b0, b1):
    inter = max(0.0, min(a1,b1) - max(a0,b0))
    union = max(a1,b1) - min(a0,b0)
    return inter / (union + 1e-12)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3", default="outputs/phase3/phase3_explanations.json")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", default="outputs/phase3_alignment_metrics.json")
    args = ap.parse_args()

    rows = json.loads(Path(args.p3).read_text(encoding="utf-8"))

    ious = []
    used = 0

    for r in rows:
        gt = r.get("gt", {})
        if gt is None: 
            continue
        if gt.get("label") is None or int(gt["label"]) != 1:
            continue
        if gt.get("start_time") is None or gt.get("end_time") is None:
            continue

        imp = r.get("temporal_importance", None)
        if not imp:
            continue

        imp = np.asarray(imp, dtype=float)
        idx = np.where(imp >= args.thr)[0]
        if len(idx) == 0:
            continue

        # predicted segment in timestep units:
        ps, pe = float(idx.min()), float(idx.max() + 1)

        # GT times are in seconds; your importance is in "feature timesteps"
        # If your features are uniform over the segment, we can compare in normalized units:
        # normalize GT to [0,T] using clip duration if available. If not, we report "timestep-space alignment".
        T = len(imp)
        gs, ge = float(gt["start_time"]), float(gt["end_time"])

        # If you can store clip_duration_sec in dataset later, use that for proper scaling.
        # For now: compare in timestep-space by mapping GT into [0,T] assuming GT was already for same clip.
        # (Many UCA splits are already per-clip segments.)
        # If gs/ge are outside timestep scale, this will look bad -> fix by adding duration mapping.
        giou = seg_iou(ps, pe, gs, ge)
        ious.append(giou)
        used += 1

    out = {
        "used_samples": used,
        f"mean_alignment_iou_thr{args.thr}": float(np.mean(ious)) if ious else None,
        "median_alignment_iou": float(np.median(ious)) if ious else None,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
