"""Reusable inference entrypoint for the trained query-complexity router.

Library use:
    from predict import Router
    r = Router()                       # loads models/distilbert_ft by default
    r.predict("best laptop for college")   # -> {"label": "COMPLEX", "prob_complex": 0.97, ...}

CLI use:
    .venv/bin/python src/predict.py "men's shirts" "best tv for bright rooms"
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
DEFAULT_MODEL = ROOT / "models" / "distilbert_ft_enriched"


# Operating point chosen from results/threshold_sweep.json: vs the argmax
# threshold 0.5, tau=0.25 lifts commerce-complex challenge recall 0.46 -> 0.60
# at +2.9pt challenge FPR and -0.7pt IID test accuracy.
DEFAULT_THRESHOLD = 0.25


class Router:
    def __init__(self, model_dir=DEFAULT_MODEL, threshold=DEFAULT_THRESHOLD):
        self.threshold = threshold
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()

    def predict(self, query: str) -> dict:
        with self.torch.no_grad():
            enc = self.tok(query, truncation=True, max_length=64, return_tensors="pt").to(self.device)
            prob = self.torch.softmax(self.model(**enc).logits, -1)[0, 1].item()
        complex_ = prob >= self.threshold
        return {
            "query": query,
            "label": "COMPLEX" if complex_ else "SIMPLE",
            "prob_complex": round(prob, 4),
            "route": "llm_overview" if complex_ else "search_backend",
        }


if __name__ == "__main__":
    r = Router()
    for q in sys.argv[1:] or ["men's shirts", "shirts for a beach wedding in hawaii in summer"]:
        print(r.predict(q))
