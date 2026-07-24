"""Build the labeling pool: cleaned, deduped, stratified sample across datasets."""

import re
from pathlib import Path

import pandas as pd

RAW = Path(__file__).parent.parent / "data" / "raw"
OUT = Path(__file__).parent.parent / "data" / "pool.csv"
SEED = 42

# dataset -> (loader, sample_size). Small sets are taken whole.
PLAN = {
    "esci": 2500,
    "home_depot": 2000,
    "msmarco": 1500,
    "wands": None,
    "trec_ps": None,
}


def load_sources():
    yield "esci", pd.read_csv(RAW / "esci" / "queries_esci_us.csv")["query"]
    yield "home_depot", pd.read_csv(RAW / "home_depot" / "train.csv", encoding="latin-1")["search_term"]
    yield "msmarco", pd.read_csv(
        RAW / "msmarco" / "queries.dev.tsv", sep="\t", header=None, names=["qid", "query"]
    )["query"]
    yield "wands", pd.read_csv(RAW / "wands" / "query.csv", sep="\t")["query"]
    yield "trec_ps", pd.read_csv(
        RAW / "trec_product_search" / "2023_test_queries.tsv",
        sep="\t", header=None, names=["qid", "query"],
    )["query"]


def clean(series):
    s = series.dropna().astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    s = s[(s.str.len() >= 3) & (s.str.len() <= 150)]
    # mostly-ASCII filter (keeps rubric/labeler in-domain English)
    s = s[s.map(lambda q: sum(ord(c) < 128 for c in q) / len(q) > 0.9)]
    return s.drop_duplicates()


def main():
    frames = []
    for name, series in load_sources():
        s = clean(series)
        n = PLAN[name]
        if n is not None and len(s) > n:
            s = s.sample(n, random_state=SEED)
        df = pd.DataFrame({"query": s})
        df["dataset"] = name
        frames.append(df)
        print(f"{name}: {len(df)} queries sampled")

    pool = pd.concat(frames, ignore_index=True)
    # cross-dataset dedupe on normalized text, keep first occurrence
    pool["norm"] = pool["query"].str.lower().str.strip()
    pool = pool.drop_duplicates("norm").drop(columns="norm")
    pool = pool.sample(frac=1, random_state=SEED).reset_index(drop=True)  # shuffle so batches mix datasets
    pool.insert(0, "qid", [f"q{i:05d}" for i in range(len(pool))])
    pool.to_csv(OUT, index=False)
    print(f"\npool: {len(pool)} total -> {OUT}")
    print(pool["dataset"].value_counts().to_string())


if __name__ == "__main__":
    main()
