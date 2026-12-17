"""Train the lightweight TF-IDF + logistic regression model and evaluate every
system (keyword rules, TF-IDF model, hybrid) on the template-disjoint test set
and the hand-written gold set. Writes models/tfidf_logreg.joblib and results/metrics_baseline.json."""
import json
import os
import sys

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from ghostjob.detector import LABELS, GhostJobDetector, SklearnBackend
from ghostjob.rules import rule_scores

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/ghostjobs_in"


def load(name):
    rows = [json.loads(l) for l in open(os.path.join(DATA, f"{name}.jsonl"))]
    return [r["text"] for r in rows], np.array([[r[l] for l in LABELS] for r in rows])


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    out = {"macro_f1": f1_score(y, pred, average="macro", zero_division=0), "micro_f1": f1_score(y, pred, average="micro", zero_division=0)}
    for i, l in enumerate(LABELS):
        out[f"{l}_f1"] = f1_score(y[:, i], pred[:, i], zero_division=0)
        out[f"{l}_precision"] = precision_score(y[:, i], pred[:, i], zero_division=0)
        out[f"{l}_recall"] = recall_score(y[:, i], pred[:, i], zero_division=0)
    # "any red flag" vs genuine: the decision a job seeker actually cares about
    yb, pb = y.max(1), pred.max(1)
    out["flag_vs_genuine_f1"] = f1_score(yb, pb, zero_division=0)
    out["genuine_false_alarm_rate"] = float(((pb == 1) & (yb == 0)).sum() / max(1, (yb == 0).sum()))
    return {k: round(float(v), 4) for k, v in out.items()}


def main():
    Xtr, ytr = load("train")
    pipe = Pipeline([
        ("feats", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=80000)),
        ])),
        ("clf", OneVsRestClassifier(LogisticRegression(C=2.0, max_iter=2000))),
    ])
    pipe.fit(Xtr, ytr)
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, "models/tfidf_logreg.joblib", compress=3)

    det = GhostJobDetector(SklearnBackend("models/tfidf_logreg.joblib"))
    results = {}
    for split in ["test", "gold"]:
        X, y = load(split)
        rules_p = np.array([[rule_scores(t)[l] for l in LABELS] for t in X])
        model_p = pipe.predict_proba(X)
        hybrid_p = np.array([[d[l] for l in LABELS] for d in det.probabilities(X)])
        results[split] = {"keyword_rules": metrics(y, rules_p), "tfidf_logreg": metrics(y, model_p), "hybrid_tfidf+rules": metrics(y, hybrid_p)}
    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/metrics_baseline.json", "w"), indent=2)
    for split, r in results.items():
        print(f"== {split}")
        for sysname, m in r.items():
            print(f"  {sysname:22s} macroF1={m['macro_f1']:.3f}  " + "  ".join(f"{l}={m[l + '_f1']:.2f}" for l in LABELS)
                  + f"  flagF1={m['flag_vs_genuine_f1']:.3f} falseAlarm={m['genuine_false_alarm_rate']:.2f}")


if __name__ == "__main__":
    main()
