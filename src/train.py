"""Train the classical classifier candidates and emit test-set predictions.

Models:
  heuristic      rule-based router (no training)
  tfidf_logreg   word+char TF-IDF -> logistic regression
  feats_gbm      18 engineered features -> HistGradientBoosting
  minilm_logreg  frozen all-MiniLM-L6-v2 embeddings -> logistic regression

Each model writes preds/<model>.csv (qid, pred, prob_complex) for the shared
test split, plus a latency entry in results/latency.json (single-query,
end-to-end featurize+predict, median over 200 queries).

--lodo runs leave-one-dataset-out for the trainable models and writes
results/lodo.json instead of touching the main preds.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from features import featurize, heuristic_predict

ROOT = Path(__file__).parent.parent
SEED = 42


def load_gold():
    gold = pd.read_csv(ROOT / "data" / "labels" / "gold.csv")
    gold["y"] = (gold["label"] == "COMPLEX").astype(int)
    return gold


def make_splits(gold):
    """70/10/20 stratified by (label, dataset); persisted for every model."""
    path = ROOT / "data" / "splits.csv"
    if path.exists():
        return pd.read_csv(path)
    strat = gold["label"] + "_" + gold["dataset"]
    trainval, test = train_test_split(gold, test_size=0.2, random_state=SEED, stratify=strat)
    strat2 = trainval["label"] + "_" + trainval["dataset"]
    train, val = train_test_split(trainval, test_size=0.125, random_state=SEED, stratify=strat2)
    out = pd.concat(
        [
            pd.DataFrame({"qid": s["qid"], "split": name})
            for s, name in ((train, "train"), (val, "val"), (test, "test"))
        ]
    )
    out.to_csv(path, index=False)
    return out


class TfidfLogreg:
    def fit(self, queries, y, val_q, val_y):
        self.vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
        Xw, Xc = self.vw.fit_transform(queries), self.vc.fit_transform(queries)
        best = (-1, None)
        for C in (0.25, 1.0, 4.0):
            clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED)
            clf.fit(hstack([Xw, Xc]), y)
            acc = clf.score(hstack([self.vw.transform(val_q), self.vc.transform(val_q)]), val_y)
            if acc > best[0]:
                best = (acc, clf)
        self.clf = best[1]
        return self

    def predict_proba(self, queries):
        X = hstack([self.vw.transform(queries), self.vc.transform(queries)])
        return self.clf.predict_proba(X)[:, 1]


class FeatsGbm:
    def fit(self, queries, y, *_):
        self.clf = HistGradientBoostingClassifier(random_state=SEED)
        self.clf.fit(featurize(queries), y)
        return self

    def predict_proba(self, queries):
        return self.clf.predict_proba(featurize(queries))[:, 1]


class MinilmLogreg:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def fit(self, queries, y, val_q, val_y):
        X = self.enc.encode(list(queries), batch_size=256, show_progress_bar=False)
        best = (-1, None)
        for C in (0.25, 1.0, 4.0):
            clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED)
            clf.fit(X, y)
            acc = clf.score(self.enc.encode(list(val_q), batch_size=256), val_y)
            if acc > best[0]:
                best = (acc, clf)
        self.clf = best[1]
        return self

    def predict_proba(self, queries):
        return self.clf.predict_proba(self.enc.encode(list(queries), batch_size=256))[:, 1]


def measure_latency(predict_one, queries, n=200):
    qs = list(queries)[:n]
    predict_one(qs[0])  # warm
    times = []
    for q in qs:
        t0 = time.perf_counter()
        predict_one(q)
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "mean_ms": float(np.mean(times)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lodo", action="store_true")
    args = ap.parse_args()

    gold = load_gold()
    (ROOT / "preds").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    if args.lodo:
        run_lodo(gold)
        return

    splits = make_splits(gold)
    g = gold.merge(splits, on="qid")
    tr, va, te = (g[g["split"] == s] for s in ("train", "val", "test"))
    print(f"splits: train={len(tr)} val={len(va)} test={len(te)}")

    latency = {}

    # heuristic
    preds = heuristic_predict(te["query"])
    pd.DataFrame(
        {"qid": te["qid"], "pred": preds, "prob_complex": [1.0 if p == "COMPLEX" else 0.0 for p in preds]}
    ).to_csv(ROOT / "preds" / "heuristic.csv", index=False)
    latency["heuristic"] = measure_latency(lambda q: heuristic_predict([q]), te["query"])
    print("heuristic done")

    models = {
        "tfidf_logreg": TfidfLogreg,
        "feats_gbm": FeatsGbm,
        "minilm_logreg": MinilmLogreg,
    }
    for name, cls in models.items():
        t0 = time.time()
        m = cls().fit(tr["query"], tr["y"], va["query"], va["y"])
        prob = m.predict_proba(te["query"])
        pd.DataFrame(
            {
                "qid": te["qid"],
                "pred": np.where(prob >= 0.5, "COMPLEX", "SIMPLE"),
                "prob_complex": prob,
            }
        ).to_csv(ROOT / "preds" / f"{name}.csv", index=False)
        latency[name] = measure_latency(lambda q, m=m: m.predict_proba([q]), te["query"])
        print(f"{name} done in {time.time() - t0:.1f}s  latency p50={latency[name]['p50_ms']:.2f}ms")

    lat_path = ROOT / "results" / "latency.json"
    existing = json.loads(lat_path.read_text()) if lat_path.exists() else {}
    existing.update(latency)
    lat_path.write_text(json.dumps(existing, indent=2))


def run_lodo(gold):
    """Leave-one-dataset-out generalization for the trainable models."""
    results = {}
    for held in sorted(gold["dataset"].unique()):
        tr = gold[gold["dataset"] != held]
        te = gold[gold["dataset"] == held]
        tr_in, va_in = train_test_split(tr, test_size=0.1, random_state=SEED, stratify=tr["label"])
        row = {"n_test": int(len(te)), "base_rate_complex": float(te["y"].mean())}
        for name, cls in (("tfidf_logreg", TfidfLogreg), ("minilm_logreg", MinilmLogreg)):
            m = cls().fit(tr_in["query"], tr_in["y"], va_in["query"], va_in["y"])
            prob = m.predict_proba(te["query"])
            pred = (prob >= 0.5).astype(int)
            acc = float((pred == te["y"].values).mean())
            # macro F1
            from sklearn.metrics import f1_score

            row[name] = {"acc": acc, "macro_f1": float(f1_score(te["y"], pred, average="macro"))}
        h = np.array([1 if p == "COMPLEX" else 0 for p in heuristic_predict(te["query"])])
        from sklearn.metrics import f1_score

        row["heuristic"] = {
            "acc": float((h == te["y"].values).mean()),
            "macro_f1": float(f1_score(te["y"], h, average="macro")),
        }
        results[held] = row
        print(held, json.dumps(row))
    (ROOT / "results" / "lodo.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
