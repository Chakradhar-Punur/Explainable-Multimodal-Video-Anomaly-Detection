# scripts/metrics_extra.py
import argparse, json
from pathlib import Path
import numpy as np

def fpr_at_recall(y_true, y_score, target_recall=0.8):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)

    # sort thresholds from high->low
    thresholds = np.unique(y_score)[::-1]
    best = None

    P = (y_true == 1).sum()
    N = (y_true == 0).sum()

    for th in thresholds:
        y_pred = (y_score >= th).astype(int)
        TP = ((y_pred == 1) & (y_true == 1)).sum()
        FP = ((y_pred == 1) & (y_true == 0)).sum()
        TN = ((y_pred == 0) & (y_true == 0)).sum()

        recall = TP / (P + 1e-12)
        fpr = FP / (N + 1e-12)

        if recall >= target_recall:
            best = {"threshold": float(th), "recall": float(recall), "fpr": float(fpr), "tn": int(TN), "fp": int(FP)}
            # stop at first threshold reaching recall (highest threshold)
            break

    return best

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="JSON with y_true and y_score OR list of {label, anomaly_prob}")
    ap.add_argument("--out", default="outputs/extra_metrics.json")
    ap.add_argument("--target_recall", type=float, default=0.8)
    args = ap.parse_args()

    preds = json.loads(Path(args.preds).read_text(encoding="utf-8"))

    # support formats:
    # 1) {"y_true":[...], "y_score":[...]}
    # 2) [{"label":1, "anomaly_prob":0.9}, ...]
    if isinstance(preds, dict) and "y_true" in preds and "y_score" in preds:
        y_true, y_score = preds["y_true"], preds["y_score"]
    elif isinstance(preds, list):
        y_true = [int(r["label"]) for r in preds]
        y_score = [float(r["anomaly_prob"]) for r in preds]
    else:
        raise ValueError("Unknown preds JSON format")

    res = {"fpr_at_recall": fpr_at_recall(y_true, y_score, args.target_recall)}
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
#Content: False Positive Rate @ 80% Recall