"""Enrichment experiment.

The base pool under-represents commerce-COMPLEX queries (the feature's actual
target), because commerce datasets are ~95-99% SIMPLE. A complexity-biased
sample of extra ESCI/Home Depot queries was labeled by the same ensemble.
Those labels are split 50/50:
  - train-extra: added to the training set of retrained models
  - challenge:   held-out "commerce-complex challenge slice" for evaluation

Because the extra sample is deliberately biased, it is NEVER added to the IID
test set; the challenge slice is reported separately (recall on commerce
COMPLEX, false-positive rate on hard commerce SIMPLE).

Writes: preds/distilbert_ft_enriched.csv + preds/tfidf_logreg_enriched.csv
(on the ORIGINAL test split), results/enrichment.json, models/distilbert_ft_enriched.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import heuristic_predict
from train import SEED, TfidfLogreg
from train_transformer import finetune, predict_proba

ROOT = Path(__file__).parent.parent


def main():
    gold = pd.read_csv(ROOT / "data" / "labels" / "gold.csv")
    gold["y"] = (gold["label"] == "COMPLEX").astype(int)
    splits = pd.read_csv(ROOT / "data" / "splits.csv")
    g = gold.merge(splits, on="qid")
    tr, va, te = (g[g["split"] == s] for s in ("train", "val", "test"))

    en = pd.read_csv(ROOT / "data" / "labels_enrich" / "gold.csv")
    en["y"] = (en["label"] == "COMPLEX").astype(int)
    en = en.sample(frac=1, random_state=SEED).reset_index(drop=True)
    half = len(en) // 2
    extra, challenge = en.iloc[:half], en.iloc[half:]
    print(
        f"enrich labels: {len(en)} ({en['label'].value_counts().to_dict()}); "
        f"train-extra={len(extra)} challenge={len(challenge)}"
    )

    tr_aug = pd.concat([tr, extra], ignore_index=True)
    out = {
        "n_enrich": int(len(en)),
        "enrich_complex_rate": float(en["y"].mean()),
        "challenge_n": int(len(challenge)),
        "challenge_complex_n": int(challenge["y"].sum()),
    }

    models = {}

    # retrained tfidf
    m = TfidfLogreg().fit(tr_aug["query"], tr_aug["y"], va["query"], va["y"])
    prob = m.predict_proba(te["query"])
    pd.DataFrame(
        {"qid": te["qid"], "pred": np.where(prob >= 0.5, "COMPLEX", "SIMPLE"), "prob_complex": prob}
    ).to_csv(ROOT / "preds" / "tfidf_logreg_enriched.csv", index=False)
    models["tfidf_logreg_enriched"] = lambda q, m=m: m.predict_proba(q) >= 0.5

    # baseline tfidf (for challenge comparison)
    m0 = TfidfLogreg().fit(tr["query"], tr["y"], va["query"], va["y"])
    models["tfidf_logreg"] = lambda q, m=m0: m.predict_proba(q) >= 0.5

    # retrained distilbert
    model, tok = finetune(tr_aug["query"], tr_aug["y"], va["query"], va["y"])
    prob = predict_proba(model, tok, te["query"])
    pd.DataFrame(
        {"qid": te["qid"], "pred": np.where(prob >= 0.5, "COMPLEX", "SIMPLE"), "prob_complex": prob}
    ).to_csv(ROOT / "preds" / "distilbert_ft_enriched.csv", index=False)
    mdir = ROOT / "models" / "distilbert_ft_enriched"
    mdir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(mdir)
    tok.save_pretrained(mdir)
    models["distilbert_ft_enriched"] = lambda q, m=model, t=tok: predict_proba(m, t, q) >= 0.5

    # baseline distilbert (already saved)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok0 = AutoTokenizer.from_pretrained(ROOT / "models" / "distilbert_ft")
    mb0 = AutoModelForSequenceClassification.from_pretrained(ROOT / "models" / "distilbert_ft").to(dev)
    models["distilbert_ft"] = lambda q: predict_proba(mb0, tok0, q) >= 0.5
    models["heuristic"] = lambda q: np.array([p == "COMPLEX" for p in heuristic_predict(q)])

    ch_y = challenge["y"].to_numpy(bool)
    out["challenge"] = {}
    for name, fn in models.items():
        pred = np.asarray(fn(challenge["query"]), bool)
        cplx, smpl = pred[ch_y], pred[~ch_y]
        out["challenge"][name] = {
            "acc": float((pred == ch_y).mean()),
            "complex_recall": float(cplx.mean()),
            "simple_fpr": float(smpl.mean()),
        }
        print(name, out["challenge"][name])

    (ROOT / "results" / "enrichment.json").write_text(json.dumps(out, indent=2))
    print("wrote results/enrichment.json")


if __name__ == "__main__":
    main()
