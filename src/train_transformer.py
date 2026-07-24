"""Fine-tune a small transformer (DistilBERT) on the gold labels (MPS-friendly).

Writes preds/distilbert_ft.csv, latency entry, and saves the model to
models/distilbert_ft for the demo server. --lodo runs leave-one-dataset-out
and appends to results/lodo.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).parent.parent
SEED = 42
BASE = "distilbert-base-uncased"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class QDS(Dataset):
    def __init__(self, queries, labels, tok):
        self.enc = tok(list(queries), truncation=True, max_length=64, padding="max_length")
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": torch.tensor(self.enc["input_ids"][i]),
            "attention_mask": torch.tensor(self.enc["attention_mask"][i]),
            "labels": torch.tensor(self.labels[i]),
        }


def finetune(tr_q, tr_y, va_q, va_y, epochs=3, bs=64, lr=3e-5):
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    dl = DataLoader(QDS(tr_q, tr_y, tok), batch_size=bs, shuffle=True)
    vdl = DataLoader(QDS(va_q, va_y, tok), batch_size=256)
    best_acc, best_state = -1, None
    for ep in range(epochs):
        model.train()
        for batch in dl:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in vdl:
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                pred = model(**batch).logits.argmax(-1)
                correct += (pred == batch["labels"]).sum().item()
                total += len(pred)
        acc = correct / total
        print(f"  epoch {ep + 1}: val acc {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, tok


@torch.no_grad()
def predict_proba(model, tok, queries, bs=256):
    model.eval()
    probs = []
    qs = list(queries)
    for i in range(0, len(qs), bs):
        enc = tok(qs[i : i + bs], truncation=True, max_length=64, padding=True, return_tensors="pt").to(DEVICE)
        logits = model(**enc).logits
        probs.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lodo", action="store_true")
    args = ap.parse_args()

    gold = pd.read_csv(ROOT / "data" / "labels" / "gold.csv")
    gold["y"] = (gold["label"] == "COMPLEX").astype(int)

    if args.lodo:
        from sklearn.model_selection import train_test_split

        path = ROOT / "results" / "lodo.json"
        results = json.loads(path.read_text()) if path.exists() else {}
        for held in sorted(gold["dataset"].unique()):
            tr = gold[gold["dataset"] != held]
            te = gold[gold["dataset"] == held]
            tr_in, va_in = train_test_split(tr, test_size=0.1, random_state=SEED, stratify=tr["label"])
            print(f"LODO hold out {held}")
            model, tok = finetune(tr_in["query"], tr_in["y"], va_in["query"], va_in["y"], epochs=2)
            pred = (predict_proba(model, tok, te["query"]) >= 0.5).astype(int)
            results.setdefault(held, {})["distilbert_ft"] = {
                "acc": float((pred == te["y"].values).mean()),
                "macro_f1": float(f1_score(te["y"], pred, average="macro")),
            }
            path.write_text(json.dumps(results, indent=2))
            print(held, results[held]["distilbert_ft"])
        return

    splits = pd.read_csv(ROOT / "data" / "splits.csv")
    g = gold.merge(splits, on="qid")
    tr, va, te = (g[g["split"] == s] for s in ("train", "val", "test"))

    t0 = time.time()
    model, tok = finetune(tr["query"], tr["y"], va["query"], va["y"])
    print(f"fine-tune took {time.time() - t0:.0f}s")

    prob = predict_proba(model, tok, te["query"])
    pd.DataFrame(
        {"qid": te["qid"], "pred": np.where(prob >= 0.5, "COMPLEX", "SIMPLE"), "prob_complex": prob}
    ).to_csv(ROOT / "preds" / "distilbert_ft.csv", index=False)

    # single-query latency
    times = []
    for q in list(te["query"])[:100]:
        t0 = time.perf_counter()
        predict_proba(model, tok, [q], bs=1)
        times.append((time.perf_counter() - t0) * 1000)
    lat_path = ROOT / "results" / "latency.json"
    lat = json.loads(lat_path.read_text()) if lat_path.exists() else {}
    lat["distilbert_ft"] = {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "mean_ms": float(np.mean(times)),
    }
    lat_path.write_text(json.dumps(lat, indent=2))

    out = ROOT / "models" / "distilbert_ft"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved model to {out}")


if __name__ == "__main__":
    main()
