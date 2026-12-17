"""Fine-tune a transformer for multi-label ghost-job detection (runs on a free
Kaggle T4 in ~10 minutes). Compares against the keyword-rules and TF-IDF
baselines on the same data, and optionally adds real scam posts from EMSCAD.

python train_transformer.py --data data/ghostjobs_in --emscad /kaggle/input/.../fake_job_postings.csv \
    --base google/muril-base-cased --out models/ghostjob-muril
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ghostjob.detector import LABELS, combine
from ghostjob.rules import rule_scores
from train_baseline import metrics


def read_jsonl(path):
    rows = [json.loads(l) for l in open(path)]
    return [r["text"] for r in rows], np.array([[r[l] for l in LABELS] for r in rows], dtype=np.float32)


def load_emscad(path, seed=0, n_genuine=1500):
    """EMSCAD fraudulent posts -> scam; a sample of the rest -> genuine. Returns train/test parts (80/20)."""
    import pandas as pd
    df = pd.read_csv(path)
    cols = [c for c in ["title", "location", "company_profile", "description", "requirements", "benefits"] if c in df.columns]
    df["text"] = df[cols].fillna("").astype(str).agg("\n".join, axis=1).str.slice(0, 2500)
    fraud = df[df.fraudulent == 1]
    real = df[df.fraudulent == 0].sample(n=min(n_genuine, (df.fraudulent == 0).sum()), random_state=seed)
    both = pd.concat([fraud, real]).sample(frac=1.0, random_state=seed)
    y = np.zeros((len(both), len(LABELS)), dtype=np.float32)
    y[:, LABELS.index("scam")] = both.fraudulent.values
    cut = int(0.8 * len(both))
    t = both.text.tolist()
    return (t[:cut], y[:cut]), (t[cut:], y[cut:])


def batches(tok, texts, labels, bs, shuffle, max_len):
    idx = list(range(len(texts)))

    def collate(b):
        enc = tok([texts[i] for i in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor(labels[b])
        return enc
    return DataLoader(idx, batch_size=bs, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, tok, texts, device, bs=64, max_len=256):
    model.eval()
    out = []
    for enc in batches(tok, texts, None, bs, False, max_len):
        enc = {k: v.to(device) for k, v in enc.items()}
        out.append(torch.sigmoid(model(**enc).logits).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ghostjobs_in")
    ap.add_argument("--emscad", default="")
    ap.add_argument("--base", default="google/muril-base-cased")
    ap.add_argument("--out", default="models/ghostjob-transformer")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--min-val-f1", type=float, default=0.5, help="exit with code 3 if the model collapses")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N training rows")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    Xtr, ytr = read_jsonl(os.path.join(args.data, "train.jsonl"))
    evalsets = {"test (template-disjoint)": read_jsonl(os.path.join(args.data, "test.jsonl")),
                "gold (hand-written)": read_jsonl(os.path.join(args.data, "gold.jsonl"))}
    if args.emscad and os.path.exists(args.emscad):
        (et, ey), (vt, vy) = load_emscad(args.emscad, args.seed)
        Xtr, ytr = Xtr + et, np.concatenate([ytr, ey])
        evalsets["EMSCAD real posts (scam only)"] = (vt, vy)
        print(f"Added {len(et)} EMSCAD posts ({int(ey[:, 0].sum())} fraudulent)")
    if args.limit:
        Xtr, ytr = Xtr[:args.limit], ytr[:args.limit]
    # 10% validation split for model selection and collapse detection
    perm = np.random.RandomState(args.seed).permutation(len(Xtr))
    nval = max(50, len(Xtr) // 10)
    Xval, yval = [Xtr[i] for i in perm[:nval]], ytr[perm[:nval]]
    Xfit, yfit = [Xtr[i] for i in perm[nval:]], ytr[perm[nval:]]
    print(f"train={len(Xtr)} device={device} base={args.base}")

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(LABELS), problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}, ignore_mismatched_sizes=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    dl = batches(tok, Xfit, yfit, args.bs, True, args.max_len)
    steps = len(dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    use_amp = args.fp16 and device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    # pos_weight counters label imbalance so the model can't win by predicting "no flag" everywhere
    pos = yfit.mean(0).clip(1e-3, 1)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, dtype=torch.float32, device=device))
    best_f1, best_ep = -1.0, -1
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for i, enc in enumerate(dl):
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = enc.pop("labels")
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), labels)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
            if i % 100 == 0:
                print(f"epoch {ep + 1} step {i}/{len(dl)} loss {loss.item():.4f}")
        vp = predict(model, tok, Xval, device, max_len=args.max_len)
        vf1 = metrics(yval.astype(int), vp)["macro_f1"]
        print(f"epoch {ep + 1} mean loss {tot / len(dl):.4f} val macro-F1 {vf1:.3f} ({time.time() - t0:.0f}s)")
        if vf1 > best_f1:
            best_f1, best_ep = vf1, ep + 1
            os.makedirs(args.out, exist_ok=True)
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
    print(f"best epoch {best_ep} val macro-F1 {best_f1:.3f}")
    if best_f1 < args.min_val_f1:
        print(f"COLLAPSED: val macro-F1 {best_f1:.3f} < {args.min_val_f1}")
        raise SystemExit(3)
    model = AutoModelForSequenceClassification.from_pretrained(args.out).to(device)

    # ---- evaluation: same data, all systems ----
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import FeatureUnion, Pipeline
    tfidf = Pipeline([("feats", FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=80000))])),
        ("clf", OneVsRestClassifier(LogisticRegression(C=2.0, max_iter=2000)))]).fit(Xtr, ytr.astype(int))
    joblib.dump(tfidf, os.path.join(args.out, "tfidf_logreg.joblib"), compress=3)

    results = {}
    for name, (X, y) in evalsets.items():
        y = y.astype(int)
        rp = np.array([[rule_scores(t)[l] for l in LABELS] for t in X])
        tp = tfidf.predict_proba(X)
        mp = predict(model, tok, X, device, max_len=args.max_len)
        hp = combine((mp + tp) / 2, rp)
        res = {"keyword_rules": metrics(y, rp), "tfidf_logreg": metrics(y, tp), "transformer": metrics(y, mp),
               "transformer+tfidf+rules (shipped)": metrics(y, hp)}
        if name.startswith("EMSCAD"):  # only the scam label is defined there
            res = {k: {m: v[m] for m in ["scam_f1", "scam_precision", "scam_recall"]} for k, v in res.items()}
        results[name] = res
        print(f"\n== {name}")
        for k, v in res.items():
            print(f"  {k:30s} " + "  ".join(f"{m}={x:.3f}" for m, x in v.items() if m in ("macro_f1", "flag_vs_genuine_f1", "genuine_false_alarm_rate", "scam_f1", "scam_recall")))
    results["config"] = vars(args) | {"train_size": len(Xfit), "val_macro_f1": round(best_f1, 4), "best_epoch": best_ep,
                                      "train_seconds": round(time.time() - t0)}
    json.dump(results, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
