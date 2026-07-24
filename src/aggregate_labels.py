"""Aggregate ensemble votes into gold labels.

Reads votes_A/votes_B (and votes_T when present) from --labels dir:
- Cohen's kappa + raw agreement between A and B
- rows where A==B  -> gold label directly
- rows where A!=B  -> need tie-breaker T; until T exists they are listed in
  disagreements.txt (feed back to label.py --variant T --qids-file ...)
- final gold.csv: qid, query, dataset, label, n_votes, unanimous

Usage: .venv/bin/python src/aggregate_labels.py --pool data/pool.csv --labels data/labels
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def read_votes(path):
    votes = {}
    if not path.exists():
        return votes
    for line in open(path):
        try:
            v = json.loads(line)
        except json.JSONDecodeError:
            continue
        if v.get("label") in ("SIMPLE", "COMPLEX"):
            votes[v["qid"]] = v["label"]  # last write wins (resume-safe)
    return votes


def cohens_kappa(pairs):
    n = len(pairs)
    if n == 0:
        return float("nan"), float("nan")
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in ("SIMPLE", "COMPLEX"))
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/pool.csv")
    ap.add_argument("--labels", default="data/labels")
    args = ap.parse_args()

    pool = pd.read_csv(args.pool)
    ldir = Path(args.labels)
    va = read_votes(ldir / "votes_A.jsonl")
    vb = read_votes(ldir / "votes_B.jsonl")
    vt = read_votes(ldir / "votes_T.jsonl")

    both = [q for q in pool["qid"] if q in va and q in vb]
    pairs = [(va[q], vb[q]) for q in both]
    po, kappa = cohens_kappa(pairs)
    print(f"pool={len(pool)}  A={len(va)}  B={len(vb)}  both={len(both)}")
    print(f"A/B raw agreement={po:.4f}  Cohen's kappa={kappa:.4f}")

    rows, missing_t = [], []
    for _, r in pool.iterrows():
        q = r["qid"]
        if q not in va or q not in vb:
            continue
        if va[q] == vb[q]:
            label, nv, unan = va[q], 2, True
        elif q in vt:
            label, nv, unan = vt[q], 3, False
        else:
            missing_t.append(str(q))
            continue
        rows.append({**r.to_dict(), "label": label, "n_votes": nv, "unanimous": unan})

    gold = pd.DataFrame(rows)
    if len(gold):
        print(f"gold={len(gold)}  ({gold['label'].value_counts().to_dict()})")
        print(f"  unanimous={int(gold['unanimous'].sum())}  tie-broken={int((~gold['unanimous']).sum())}")
        gold.to_csv(ldir / "gold.csv", index=False)
        print(f"wrote {ldir / 'gold.csv'}")
    if missing_t:
        (ldir / "disagreements.txt").write_text("\n".join(missing_t))
        print(f"{len(missing_t)} disagreements need variant T -> {ldir / 'disagreements.txt'}")

    # per-dataset disagreement rate (labeling difficulty signal)
    if "dataset" in pool.columns and both:
        dfb = pool[pool["qid"].isin(set(both))].copy()
        dfb["agree"] = [va[q] == vb[q] for q in dfb["qid"]]
        print("\nA/B agreement by dataset:")
        print(dfb.groupby("dataset")["agree"].agg(["mean", "count"]).to_string())


if __name__ == "__main__":
    main()
