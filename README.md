# Commerce Query Router

**Code:** https://github.com/verma7/commerce-query-router ·
**Research report:** https://verma7.com/research/query-routing/ ·
**Live demo:** https://verma7.com/research/query-routing/demo/

Binary classifier that routes e-commerce search queries either to the
traditional search backend (**SIMPLE**, e.g. "men's shirts") or to an
LLM-generated shopping overview (**COMPLEX**, e.g. "shirts for a beach wedding
in Hawaii in summer").

Recommended model: fine-tuned DistilBERT trained on ensemble-labeled queries
from 5 public datasets, operating at threshold τ=0.25
(~95% IID accuracy, ~5ms single-query latency on Apple Silicon).

## Quick start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pandas pyarrow scikit-learn \
    sentence-transformers transformers torch matplotlib python-dotenv requests accelerate

# classify queries (uses models/distilbert_ft_enriched)
.venv/bin/python src/predict.py "best laptop for college student"

# interactive demo -> http://localhost:8642
.venv/bin/python demo/server.py
```

Library use:

```python
from predict import Router
router = Router()                # optional: Router(threshold=0.25)
router.predict("gifts for 10 year old who likes space")
# {'label': 'COMPLEX', 'prob_complex': 0.98, 'route': 'llm_overview', ...}
```

## Pipeline (reproduce from scratch)

Secrets: put `GEMINI_API_KEY=...` in `.env` (used only for labeling and the
LLM baseline).

1. `src/prepare_pool.py` — sample + clean 6.7k queries from the 5 raw datasets
   (ESCI, Home Depot, MS MARCO, WANDS, TREC Product Search) into `data/pool.csv`.
2. `src/label.py --variant A|B|T` — Gemini 2.5 Flash ensemble labeling
   (two independent prompt variants + tie-breaker; rubric in `src/rubric.py`).
3. `src/aggregate_labels.py` — majority labels, Cohen's kappa, disagreement list.
4. `src/train.py` — heuristic / TF-IDF+LogReg / engineered-features GBM /
   MiniLM+LogReg; `--lodo` for leave-one-dataset-out.
5. `src/train_transformer.py` — fine-tune DistilBERT (`--lodo` supported).
6. `src/train_enriched.py` — commerce-complex enrichment experiment
   (extra biased sample: train-half + challenge-eval-half).
7. `src/gemini_classify.py` — few-shot LLM baseline on the test split.
8. `src/evaluate.py` — metrics, bootstrap CIs, calibration, per-dataset
   breakdown -> `results/metrics.json`.

Datasets are not committed (see `data/raw/MANIFEST.json` for sources/licenses).
Full methodology and results: https://verma7.com/research/query-routing/

`deploy/` contains the int8 ONNX export and the lightweight server that powers
the live demo (see `HOSTING.md` in verma7/verma7.com for the VM setup).
