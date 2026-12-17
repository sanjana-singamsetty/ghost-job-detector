"""Train a compact word TF-IDF + logistic regression model and export it, with
the red-flag rules, to web/model.json for the static (in-browser) demo.

python export_web_model.py [--emscad fake_job_postings.csv]
"""
import argparse
import json
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ghostjob.detector import LABELS
from ghostjob.rules import FRESHER, RULES
from train_transformer import load_emscad, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ghostjobs_in")
    ap.add_argument("--emscad", default="")
    ap.add_argument("--out", default="web/model.json")
    args = ap.parse_args()
    X, y = read_jsonl(os.path.join(args.data, "train.jsonl"))
    if args.emscad and os.path.exists(args.emscad):
        (et, ey), _ = load_emscad(args.emscad)
        X, y = X + et, np.concatenate([y, ey])
    # token_pattern mirrors the JS tokenizer in web/index.html
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True, token_pattern=r"(?u)\b\w\w+\b")
    Xv = vec.fit_transform(X)
    coefs, inter = [], []
    for i in range(len(LABELS)):
        clf = LogisticRegression(C=4.0, max_iter=2000).fit(Xv, y[:, i].astype(int))
        coefs.append(clf.coef_[0])
        inter.append(float(clf.intercept_[0]))
    vocab = sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])
    model = {
        "labels": LABELS,
        "vocab": [w for w, _ in vocab],
        "idf": [round(float(v), 4) for v in vec.idf_],
        "coef": [[round(float(c), 4) for c in row] for row in coefs],
        "intercept": [round(v, 4) for v in inter],
        "rules": [{"label": l, "rule": n, "pattern": p, "reason": r, "weight": w} for l, n, p, r, w in RULES],
        "fresher": FRESHER,
        "train_size": len(X),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(model, open(args.out, "w"), ensure_ascii=False, separators=(",", ":"))
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB, {len(vocab)} features, {len(X)} examples)")
    # parity fixture: python probabilities for a few texts, checked by web/test_parity.js
    samples = [json.loads(l)["text"] for l in open(os.path.join(args.data, "gold.jsonl"))][:12]
    P = np.stack([1 / (1 + np.exp(-(vec.transform(samples) @ np.array(coefs[i]) + inter[i]))) for i in range(len(LABELS))], 1)
    json.dump({"texts": samples, "probs": P.round(4).tolist()}, open(os.path.join(os.path.dirname(args.out), "parity.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
