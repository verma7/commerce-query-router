"""Lightweight query-router API for the verma7.com VM (e2-micro friendly).

Serves GET /classify?q=... using the int8 ONNX export of distilbert_ft_enriched.
Dependencies: onnxruntime, tokenizers, numpy (no torch/transformers).
Caddy reverse-proxies /classify to this process; the demo page is a static file.
"""

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = Path(__file__).parent
THRESHOLD = 0.25  # operating point from results/threshold_sweep.json

tokenizer = Tokenizer.from_file(str(HERE / "tokenizer" / "tokenizer.json"))
tokenizer.enable_truncation(max_length=64)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1  # e2-micro has 0.25-2 shared vCPU; keep it polite
session = ort.InferenceSession(str(HERE / "model.int8.onnx"), opts, providers=["CPUExecutionProvider"])


def classify(query: str) -> dict:
    enc = tokenizer.encode(query)
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    t0 = time.perf_counter()
    logits = session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0][0]
    ms = (time.perf_counter() - t0) * 1000
    e = np.exp(logits - logits.max())
    prob = float(e[1] / e.sum())
    complex_ = prob >= THRESHOLD
    return {
        "query": query,
        "label": "COMPLEX" if complex_ else "SIMPLE",
        "prob_complex": round(prob, 4),
        "route": "llm_overview" if complex_ else "search_backend",
        "model_ms": round(ms, 1),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        if u.path != "/classify":
            self.send_error(404)
            return
        q = parse_qs(u.query).get("q", [""])[0].strip()[:300]
        body = json.dumps(classify(q) if q else {"error": "empty query"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("query-router on 127.0.0.1:8642", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8642), Handler).serve_forever()
