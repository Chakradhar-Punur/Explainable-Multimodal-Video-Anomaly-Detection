# scripts/eval_phase2_metrics_plus.py
import argparse, json
from pathlib import Path
import numpy as np

def tiou(a_s, a_e, b_s, b_e):
    inter = max(0.0, min(a_e, b_e) - max(a_s, b_s))
    union = max(a_e, b_e) - min(a_s, b_s)
    return inter / (union + 1e-12)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/uca_val_annotations_with_features_split.json")
    ap.add_argument("--pred", default="outputs/phase2_val_predictions.json")
    ap.add_argument("--out", default="outputs/phase2_metrics_plus.json")
    ap.add_argument("--iou_thr", type=float, default=0.5)
    args = ap.parse_args()

    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    pred = json.loads(Path(args.pred).read_text(encoding="utf-8"))

    # pred may be list of dicts
    pred_map = {}
    if isinstance(pred, list):
        for r in pred:
            vid = r.get("video_id")
            if vid is not None:
                pred_map[vid] = r
    elif isinstance(pred, dict):
        pred_map = pred
    else:
        raise ValueError("Unknown pred format")

    ious, start_errs, end_errs = [], [], []
    hit = 0
    n = 0

    for r in gt:
        if int(r.get("label", 0)) != 1:
            continue  # evaluate localization on anomalies only

        vid = r["video_id"]
        if vid not in pred_map:
            continue

        gs, ge = float(r["start_time"]), float(r["end_time"])
        pr = pred_map[vid]
        ps, pe = float(pr["pred_start"]), float(pr["pred_end"])

        i = tiou(gs, ge, ps, pe)
        ious.append(i)
        start_errs.append(abs(ps - gs))
        end_errs.append(abs(pe - ge))
        hit += int(i >= args.iou_thr)
        n += 1

    out = {
        "num_anomaly_samples_eval": n,
        f"R@1_IoU@{args.iou_thr}": float(hit / (n + 1e-12)),
        "mean_tIoU": float(np.mean(ious)) if ious else None,
        "median_tIoU": float(np.median(ious)) if ious else None,
        "mean_start_error_sec": float(np.mean(start_errs)) if start_errs else None,
        "mean_end_error_sec": float(np.mean(end_errs)) if end_errs else None,
        # One reasonable "localization precision" proxy:
        "localization_precision_proxy": float(np.mean(ious) / (1.0 + np.mean(start_errs) + np.mean(end_errs))) if ious else None
    }

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
#content: Temporal Localization Accuracy (R@1 IoU=0.5 etc.) + ✅ 3) Localization Precision