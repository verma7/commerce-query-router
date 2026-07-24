"""Gemini 2.5 Flash few-shot classifier baseline (test split only).

Deliberately does NOT reuse the labeling rubric: it gets a short instruction
plus 10 few-shot examples, approximating how a production LLM router would be
prompted. Note the circularity caveat: gold labels also come from Gemini
(different prompts + ensemble), so this baseline's score is likely optimistic.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from label import call_gemini

ROOT = Path(__file__).parent.parent

FEWSHOT = """\
Classify e-commerce search queries. SIMPLE = a normal product search page fully
answers it (product/category/brand/attribute lookup). COMPLEX = the shopper
would benefit from an AI-written overview (advice, recommendations, comparisons,
occasion/persona inference, how-to, compatibility).

Examples:
"men's shirts" -> SIMPLE
"levi's 501 36x32" -> SIMPLE
"kitchen faucet brushed nickel" -> SIMPLE
"tv under 500" -> SIMPLE
"wedding dress" -> SIMPLE
"shirts for a beach wedding in hawaii" -> COMPLEX
"best vacuum for pet hair" -> COMPLEX
"dyson v15 vs shark stratos" -> COMPLEX
"gifts for 10 year old who likes space" -> COMPLEX
"how to fix squeaky hardwood floor" -> COMPLEX

Label each numbered query. Respond with a JSON array:
[{"i": <number>, "label": "SIMPLE" or "COMPLEX"}]. No other text.

Queries:
{queries}"""


def main():
    load_dotenv(ROOT / ".env")
    api_key = os.environ["GEMINI_API_KEY"]

    gold = pd.read_csv(ROOT / "data" / "labels" / "gold.csv")
    splits = pd.read_csv(ROOT / "data" / "splits.csv")
    te = gold.merge(splits, on="qid")
    te = te[te["split"] == "test"].reset_index(drop=True)
    print(f"classifying {len(te)} test queries")

    preds = {}
    B = 25
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def do_batch(start):
        chunk = te.iloc[start : start + B]
        numbered = "\n".join(f"{j + 1}. {q}" for j, q in enumerate(chunk["query"]))
        parsed, _ = call_gemini(api_key, FEWSHOT.replace("{queries}", numbered), 0)
        by_i = {int(o["i"]): o.get("label", "").upper() for o in parsed if "i" in o}
        return {chunk.iloc[j]["qid"]: by_i.get(j + 1) for j in range(len(chunk))}

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(do_batch, s) for s in range(0, len(te), B)]
        for i, f in enumerate(as_completed(futs)):
            preds.update(f.result())
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(futs)} batches")

    rows = []
    for _, r in te.iterrows():
        p = preds.get(r["qid"])
        if p not in ("SIMPLE", "COMPLEX"):
            p = "SIMPLE"  # safe default on parse failure
        rows.append({"qid": r["qid"], "pred": p, "prob_complex": 1.0 if p == "COMPLEX" else 0.0})
    pd.DataFrame(rows).to_csv(ROOT / "preds" / "gemini_fewshot.csv", index=False)

    # single-query latency, 30 calls
    times = []
    for q in list(te["query"])[:30]:
        t0 = time.perf_counter()
        call_gemini(api_key, FEWSHOT.replace("{queries}", f"1. {q}"), 0)
        times.append((time.perf_counter() - t0) * 1000)
    lat_path = ROOT / "results" / "latency.json"
    lat = json.loads(lat_path.read_text()) if lat_path.exists() else {}
    lat["gemini_fewshot"] = {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "mean_ms": float(np.mean(times)),
    }
    lat_path.write_text(json.dumps(lat, indent=2))
    print("done; latency p50", lat["gemini_fewshot"]["p50_ms"])


if __name__ == "__main__":
    main()
