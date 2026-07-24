"""Evaluate all prediction files on the shared test split.

Outputs results/metrics.json with, per model:
  accuracy, macro-F1, per-class precision/recall/F1, ROC-AUC (if graded probs),
  bootstrap 95% CIs (accuracy, macro-F1), confusion matrix, per-dataset accuracy,
  calibration bins (10), and latency (joined from results/latency.json).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).parent.parent
RNG = np.random.default_rng(42)
N_BOOT = 2000


def bootstrap_ci(y, pred, metric):
    n = len(y)
    stats = []
    for _ in range(N_BOOT):
        idx = RNG.integers(0, n, n)
        stats.append(metric(y[idx], pred[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    gold = pd.read_csv(ROOT / "data" / "labels" / "gold.csv")
    splits = pd.read_csv(ROOT / "data" / "splits.csv")
    te = gold.merge(splits, on="qid")
    te = te[te["split"] == "test"]

    lat_path = ROOT / "results" / "latency.json"
    latency = json.loads(lat_path.read_text()) if lat_path.exists() else {}

    out = {"test_size": int(len(te)), "base_rate_complex": float((te["label"] == "COMPLEX").mean())}
    models = {}
    for f in sorted((ROOT / "preds").glob("*.csv")):
        name = f.stem
        p = te.merge(pd.read_csv(f), on="qid")
        y = (p["label"] == "COMPLEX").to_numpy(int)
        yhat = (p["pred"] == "COMPLEX").to_numpy(int)
        prob = p["prob_complex"].to_numpy(float)

        acc = float((y == yhat).mean())
        prec, rec, f1, _ = precision_recall_fscore_support(y, yhat, labels=[0, 1], zero_division=0)
        macro = float(f1_score(y, yhat, average="macro"))
        graded = len(np.unique(prob)) > 2
        m = {
            "n": int(len(p)),
            "accuracy": acc,
            "accuracy_ci": bootstrap_ci(y, yhat, lambda a, b: (a == b).mean()),
            "macro_f1": macro,
            "macro_f1_ci": bootstrap_ci(y, yhat, lambda a, b: f1_score(a, b, average="macro")),
            "simple": {"precision": float(prec[0]), "recall": float(rec[0]), "f1": float(f1[0])},
            "complex": {"precision": float(prec[1]), "recall": float(rec[1]), "f1": float(f1[1])},
            "roc_auc": float(roc_auc_score(y, prob)) if graded else None,
            "confusion": confusion_matrix(y, yhat, labels=[0, 1]).tolist(),
            "per_dataset_acc": {
                ds: float((sub["label"] == sub["pred"]).mean())
                for ds, sub in p.groupby("dataset")
            },
            "latency": latency.get(name),
        }
        if graded:
            bins = np.clip((prob * 10).astype(int), 0, 9)
            m["calibration"] = [
                {
                    "bin": int(b),
                    "mean_prob": float(prob[bins == b].mean()),
                    "frac_complex": float(y[bins == b].mean()),
                    "n": int((bins == b).sum()),
                }
                for b in range(10)
                if (bins == b).sum() > 0
            ]
        models[name] = m
        print(
            f"{name:16} acc={acc:.4f} [{m['accuracy_ci'][0]:.4f},{m['accuracy_ci'][1]:.4f}] "
            f"macroF1={macro:.4f} auc={m['roc_auc'] and round(m['roc_auc'], 4)}"
        )

    out["models"] = models
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    print("wrote results/metrics.json")


if __name__ == "__main__":
    main()
