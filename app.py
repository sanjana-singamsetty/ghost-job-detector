"""Gradio demo for Ghost Job Detector. Runs on a free CPU Space.

Backend: the fine-tuned transformer from the Hub (MODEL_ID env var) when it
loads, otherwise the bundled TF-IDF model. Both are combined with the
transparent red-flag rules that quote the offending lines.
"""
import html
import os

import gradio as gr

from ghostjob import EnsembleBackend, GhostJobDetector, HFBackend, SklearnBackend

MODEL_ID = os.environ.get("MODEL_ID", "")
backend = None
if MODEL_ID:
    try:
        backend = EnsembleBackend(HFBackend(MODEL_ID), SklearnBackend(os.path.join(os.path.dirname(__file__), "models", "tfidf_logreg.joblib")))
    except Exception as e:  # noqa: BLE001
        print(f"Could not load {MODEL_ID}: {e}; falling back to TF-IDF model")
if backend is None:
    backend = SklearnBackend(os.path.join(os.path.dirname(__file__), "models", "tfidf_logreg.joblib"))
detector = GhostJobDetector(backend)

EXAMPLES = [
    "Congratulations! You are shortlisted for Ground Staff at a leading airline. Salary ₹38,000 + accommodation. "
    "Kindly deposit a refundable ₹2,850 for uniform and training kit to confirm your seat. Contact HR on WhatsApp +91 98XXXXXX21.",
    "Junior Data Analyst (Freshers welcome!)\nRequirements: Minimum 5 years of experience in SQL, Python, Tableau, Spark, Airflow and team management.\n"
    "Salary: ₹2.4 LPA fixed.\nPosted 4 months ago · Reposted · 1,200+ applicants.",
    "Urgent requirement for Back Office Executive in a reputed MNC. Send your CV with Aadhaar, PAN, 10th & 12th marksheets, "
    "current CTC and 2 passport photos to jobsdesk.india@gmail.com. Company name will be disclosed after shortlisting.",
    "We're always on the lookout for great engineers! There may not be an opening right now, but join our talent community "
    "and we'll reach out when the right role opens. Applications reviewed on a rolling basis.",
    "Backend Engineer (Go), Bengaluru, hybrid. You'll own the ledger service that settles merchant payouts. 3-5 years with Go or Java "
    "and Postgres. CTC ₹18-26 LPA. Process: screening call, two technical rounds, team chat. Apply on our careers page. "
    "We never charge candidates any fee.",
    "Aapka selection ho gaya hai! Ghar baithe kamayein ₹50,000 mahina. Joining ke liye ₹1,499 registration fees jama karein. "
    "Telegram join karo @wfh_india_tasks",
]

CSS = """
.gauge {border-radius:16px;padding:18px 22px;color:white;font-family:Inter,system-ui,sans-serif}
.gauge .score {font-size:56px;font-weight:800;line-height:1}
.gauge .verdict {font-size:20px;font-weight:600;margin-top:6px}
.card {border:1px solid #e5e7eb;border-radius:14px;padding:14px 16px;margin:10px 0;background:#fff;color:#111}
.card h3 {margin:0 0 6px 0;font-size:17px}
.quote {border-left:4px solid #f59e0b;background:#fffbeb;padding:8px 10px;margin:8px 0;border-radius:6px;font-style:italic;color:#111}
.reason {font-size:13px;color:#374151;margin:2px 0 6px 0}
.advice {font-size:13px;color:#065f46;background:#ecfdf5;padding:6px 10px;border-radius:6px}
.green {color:#065f46;font-size:14px}
"""


def color(score):
    return "#dc2626" if score >= 70 else "#ea580c" if score >= 40 else "#ca8a04" if score >= 20 else "#16a34a"


def render(text):
    if not text or len(text.strip()) < 20:
        return "<p>Paste a job post, recruiter message or JD (at least a couple of lines).</p>", {}
    rep = detector.analyze(text)
    out = [f"<div class='gauge' style='background:{color(rep.risk_score)}'><div class='score'>{rep.risk_score}<span style='font-size:22px'>/100</span></div>"
           f"<div class='verdict'>{html.escape(rep.verdict)}</div><div style='font-size:12px;opacity:.85'>Risk score · model: {backend.name}</div></div>"]
    if not rep.findings:
        out.append("<div class='card'><h3>✅ No red flags found</h3><div class='reason'>Still verify the company on its official site before sharing documents.</div></div>")
    for f in rep.findings:
        quotes = "".join(f"<div class='quote'>“{html.escape(q)}”</div><div class='reason'>{html.escape(r)}</div>" for q, r in f.evidence)
        out.append(f"<div class='card'><h3>{html.escape(f.title)} · {int(round(100 * f.probability))}%</h3>{quotes}"
                   f"<div class='advice'>What to do: {html.escape(f.advice)}</div></div>")
    if rep.green_flags:
        out.append("<div class='card'><h3>Green flags</h3>" + "".join(f"<div class='green'>✔ {html.escape(g)}</div>" for g in rep.green_flags) + "</div>")
    labels = {"Scam": rep.probabilities["scam"], "Ghost job": rep.probabilities["ghost"],
              "Data harvesting": rep.probabilities["harvesting"], "Inflated JD": rep.probabilities["inflated"]}
    return "".join(out), labels


with gr.Blocks(title="Ghost Job Detector", css=CSS) as demo:
    gr.Markdown("# 👻 Ghost Job Detector\nPaste any job post, LinkedIn/Naukri JD or WhatsApp recruiter message. "
                "The model flags **scams**, **ghost jobs**, **resume/data harvesting** and **inflated JDs**, and quotes the exact lines that triggered each flag.")
    with gr.Row():
        with gr.Column(scale=5):
            inp = gr.Textbox(lines=12, label="Job post", placeholder="Paste the job description or recruiter message here…")
            btn = gr.Button("Check this job", variant="primary")
            gr.Examples(EXAMPLES, inp, label="Try an example")
        with gr.Column(scale=6):
            out_html = gr.HTML()
            out_lbl = gr.Label(label="Per-flag probability", num_top_classes=4)
    btn.click(render, inp, [out_html, out_lbl])
    inp.submit(render, inp, [out_html, out_lbl])
    gr.Markdown("Built for job seekers in India. Not legal advice: always verify the employer independently. "
                "Report fraud at [cybercrime.gov.in](https://cybercrime.gov.in) or call 1930.")

if __name__ == "__main__":
    demo.launch()
