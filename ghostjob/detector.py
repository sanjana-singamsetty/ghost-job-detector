"""Ghost Job Detector: model + rules -> per-flag verdicts with quoted evidence."""
import math
from dataclasses import dataclass, field

from .rules import run_rules, sentences, rule_scores

LABELS = ["scam", "ghost", "harvesting", "inflated"]
TITLES = {
    "scam": "💸 Likely scam",
    "ghost": "👻 Ghost job (probably no real vacancy)",
    "harvesting": "🪤 Resume / data harvesting",
    "inflated": "🎈 Inflated or contradictory JD",
}
ADVICE = {
    "scam": "Do not pay anything or share OTPs. Verify the company on its official website and the MCA registry, and report it at cybercrime.gov.in.",
    "ghost": "Don't spend time tailoring an application. Check if the company's careers page lists this role and when it was last updated.",
    "harvesting": "Never send Aadhaar, PAN, bank or salary documents before a real offer from a verifiable company email.",
    "inflated": "Expect a mismatch between title and real expectations. Ask the recruiter to clarify level, pay and scope before applying.",
}
THRESHOLD = 0.5


class SklearnBackend:
    name = "tfidf-logreg"

    def __init__(self, path):
        import joblib
        self.pipe = joblib.load(path)

    def predict(self, texts):
        probs = self.pipe.predict_proba(texts)
        return [dict(zip(LABELS, map(float, row))) for row in probs]


class HFBackend:
    name = "transformer"

    def __init__(self, model_id, device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    def predict(self, texts):
        with self.torch.no_grad():
            enc = self.tok(texts, truncation=True, max_length=256, padding=True, return_tensors="pt")
            p = self.torch.sigmoid(self.model(**enc).logits).tolist()
        return [dict(zip(self.labels, row)) for row in p]


class EnsembleBackend:
    """Average of several backends (the shipped model: fine-tuned transformer + TF-IDF)."""

    def __init__(self, *backends):
        self.backends = backends
        self.name = " + ".join(b.name for b in backends)

    def predict(self, texts):
        outs = [b.predict(texts) for b in self.backends]
        return [{l: sum(o[i][l] for o in outs) / len(outs) for l in LABELS} for i in range(len(texts))]


@dataclass
class Finding:
    label: str
    title: str
    probability: float
    evidence: list = field(default_factory=list)  # list of (quote, reason)
    advice: str = ""


@dataclass
class Report:
    risk_score: int
    verdict: str
    findings: list
    probabilities: dict
    green_flags: list


def combine(p_model, p_rule):
    """Hybrid score: the model's probability, boosted (noisy-OR) by strong rule hits."""
    return 1 - (1 - p_model) * (1 - 0.8 * p_rule)


class GhostJobDetector:
    def __init__(self, backend):
        self.backend = backend

    def probabilities(self, texts):
        model_p = self.backend.predict(texts)
        out = []
        for t, mp in zip(texts, model_p):
            rp = rule_scores(t)
            out.append({l: combine(mp[l], rp[l]) for l in LABELS})
        return out

    def analyze(self, text):
        text = (text or "").strip()
        probs = self.probabilities([text])[0]
        flags = run_rules(text)
        sents = sentences(text)
        sent_probs = self.backend.predict(sents) if sents else []
        findings = []
        for l in LABELS:
            if probs[l] < THRESHOLD:
                continue
            ev = [(f.evidence, f.reason) for f in flags if f.label == l]
            if not ev and sent_probs:  # fall back to model attribution: most suspicious sentence
                best = max(range(len(sents)), key=lambda i: sent_probs[i][l])
                if sent_probs[best][l] > 0.3:
                    ev = [(sents[best], "The model finds this sentence most typical of this pattern.")]
            findings.append(Finding(l, TITLES[l], probs[l], ev[:3], ADVICE[l]))
        # risk: weighted noisy-OR (scam is worst)
        w = {"scam": 1.0, "harvesting": 0.85, "ghost": 0.7, "inflated": 0.5}
        # soft threshold: probabilities below 0.25 add nothing, above 0.75 count fully
        soft = {l: min(1.0, max(0.0, (probs[l] - 0.25) / 0.5)) for l in LABELS}
        risk = 1 - math.prod(1 - w[l] * soft[l] for l in LABELS)
        risk = int(round(100 * risk))
        danger = any(f.label in ("scam", "harvesting") for f in findings)
        if risk >= 70 and danger:
            verdict = "🔴 High risk: do not pay or share documents"
        elif risk >= 40 and not danger:
            verdict = "🟠 Likely a waste of your application"
        elif risk >= 40:
            verdict = "🟠 Suspicious: verify before applying"
        else:
            verdict = "🟡 Minor concerns" if risk >= 20 else "🟢 Looks genuine"
        green = []
        low = text.lower()
        if any(k in low for k in ["never ask", "do not charge", "never charge", "no fees", "no fee", "never asks"]):
            green.append("States clearly that no fees are charged.")
        if any(k in low for k in ["lpa", "per month", "/month", "ctc", "stipend"]) and "scam" not in [f.label for f in findings]:
            green.append("Discloses a salary range.")
        if any(k in low for k in ["round", "interview process", "selection process", "assessment"]):
            green.append("Describes a concrete interview process.")
        if "careers" in low or "careers page" in low or "@" in low and not any(d in low for d in ["gmail", "yahoo", "outlook", "rediff", "hotmail"]):
            green.append("Points to an official channel to apply.")
        return Report(risk, verdict, findings, probs, green if risk < 70 else [])
