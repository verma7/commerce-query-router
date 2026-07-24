"""Gemini 2.5 Flash ensemble labeling pipeline.

Two independent prompt variants label every query in batches; a third
tie-breaker variant runs only on disagreements. Majority label wins.
All raw votes are cached to JSONL so the run is resumable and agreement
statistics (Cohen's kappa) can be computed afterwards.

Usage:
  .venv/bin/python src/label.py --pool data/pool.csv --out data/labels \
      [--variant A|B|T] [--limit N] [--batch-size 25] [--concurrency 8]
"""

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from rubric import RUBRIC

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MODEL = "gemini-2.5-flash"

# Variant A: rubric verbatim, label-only, deterministic.
# Variant B: paraphrased task framing, forces per-query rationale first
#            (independent "annotator" with a different reasoning path).
# Variant T: tie-breaker, rubric verbatim + rationale, higher thinking budget.
PROMPT_A = (
    RUBRIC
    + "\n\nLabel each numbered query below. Respond with a JSON array, one object "
    'per query: {"i": <number>, "label": "SIMPLE" or "COMPLEX"}. No other text.\n\nQueries:\n{queries}'
)

PROMPT_B = (
    "You route search queries at an online retailer. Route a query to OVERVIEW "
    "when a written AI shopping-guide answer (synthesizing options, explaining "
    "trade-offs, translating context into product choices) would clearly help "
    "the shopper beyond a plain ranked product grid. Route to GRID when the "
    "query is a direct product/category/attribute lookup that a normal search "
    "page already answers completely.\n\nReference rubric:\n"
    + RUBRIC
    + "\n\nFor each numbered query, think briefly about what the shopper needs, then "
    'decide. Respond with a JSON array, one object per query: {"i": <number>, '
    '"why": "<max 12 words>", "label": "GRID" or "OVERVIEW"}. No other text.\n\nQueries:\n{queries}'
)

PROMPT_T = (
    RUBRIC
    + "\n\nTwo annotators disagreed on the queries below. You are the expert "
    "adjudicator: apply the rubric strictly, especially the tie-breakers. "
    'Respond with a JSON array: {"i": <number>, "why": "<max 12 words>", '
    '"label": "SIMPLE" or "COMPLEX"}. No other text.\n\nQueries:\n{queries}'
)

VARIANTS = {
    "A": (PROMPT_A, {"SIMPLE": "SIMPLE", "COMPLEX": "COMPLEX"}, 0),
    "B": (PROMPT_B, {"GRID": "SIMPLE", "OVERVIEW": "COMPLEX"}, 0),
    "T": (PROMPT_T, {"SIMPLE": "SIMPLE", "COMPLEX": "COMPLEX"}, 512),
}

_print_lock = threading.Lock()


def call_gemini(api_key: str, prompt: str, thinking_budget: int, max_retries: int = 6):
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": thinking_budget},
        },
    }
    delay = 2.0
    for attempt in range(max_retries):
        try:
            r = requests.post(
                API_URL.format(model=MODEL),
                params={"key": api_key},
                json=body,
                timeout=180,
            )
            if r.status_code == 429 or r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            data = r.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            usage = data.get("usageMetadata", {})
            return json.loads(text), usage
        except Exception as e:  # noqa: BLE001 - retry anything transient
            if attempt == max_retries - 1:
                raise
            with _print_lock:
                print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(delay + random.random())
            delay = min(delay * 2, 60)
    raise RuntimeError("unreachable")


def label_batch(api_key, variant, batch):
    """batch: list of (qid, query). Returns list of vote dicts."""
    template, mapping, budget = VARIANTS[variant]
    numbered = "\n".join(f"{i + 1}. {q}" for i, (_, q) in enumerate(batch))
    prompt = template.replace("{queries}", numbered)
    parsed, usage = call_gemini(api_key, prompt, budget)
    by_i = {int(o["i"]): o for o in parsed if isinstance(o, dict) and "i" in o}
    votes = []
    for i, (qid, q) in enumerate(batch):
        obj = by_i.get(i + 1)
        raw = str((obj or {}).get("label", "")).strip().upper()
        label = mapping.get(raw)
        votes.append(
            {
                "qid": qid,
                "query": q,
                "variant": variant,
                "label": label,  # None => parse failure for this row
                "why": (obj or {}).get("why"),
                "usage": {
                    "in": usage.get("promptTokenCount"),
                    "out": usage.get("candidatesTokenCount"),
                    "think": usage.get("thoughtsTokenCount"),
                },
            }
        )
    return votes


def run_variant(api_key, variant, todo, out_path, batch_size, concurrency):
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    print(f"variant {variant}: {len(todo)} queries in {len(batches)} batches")
    done = 0
    with open(out_path, "a") as f, ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(label_batch, api_key, variant, b): b for b in batches}
        for fut in as_completed(futs):
            try:
                votes = fut.result()
            except Exception as e:  # noqa: BLE001
                with _print_lock:
                    print(f"  batch FAILED permanently: {e}", file=sys.stderr)
                continue
            with _print_lock:
                for v in votes:
                    f.write(json.dumps(v) + "\n")
                f.flush()
                done += 1
                if done % 20 == 0:
                    print(f"  {done}/{len(batches)} batches")
    print(f"variant {variant}: finished")


def load_done(out_path):
    done = set()
    if Path(out_path).exists():
        for line in open(out_path):
            try:
                v = json.loads(line)
                if v.get("label") in ("SIMPLE", "COMPLEX"):
                    done.add(v["qid"])
            except json.JSONDecodeError:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/pool.csv")
    ap.add_argument("--out", default="data/labels")
    ap.add_argument("--variant", required=True, choices=["A", "B", "T"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--qids-file", help="only label qids listed in this file (one per line)")
    args = ap.parse_args()

    load_dotenv(Path(__file__).parent.parent / ".env")
    api_key = os.environ["GEMINI_API_KEY"]

    pool = pd.read_csv(args.pool)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"votes_{args.variant}.jsonl"

    todo = list(zip(pool["qid"], pool["query"]))
    if args.qids_file:
        keep = set(Path(args.qids_file).read_text().split())
        todo = [(q, t) for q, t in todo if str(q) in keep]
    done = load_done(out_path)
    todo = [(q, t) for q, t in todo if q not in done]
    if args.limit:
        todo = todo[: args.limit]
    if not todo:
        print("nothing to do")
        return
    run_variant(api_key, args.variant, todo, out_path, args.batch_size, args.concurrency)


if __name__ == "__main__":
    main()
