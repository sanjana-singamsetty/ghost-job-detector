"""Publish the model, dataset and Gradio Space to the Hugging Face Hub.

python publish_hf.py --model-dir models/ghostjob-transformer --token $HF_TOKEN
Use --dry-run to only build the folders under build/ without uploading.
"""
import argparse
import json
import os
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))


def table(res):
    rows = ["| System | Macro F1 | Any-flag F1 | False alarms on genuine posts |", "|---|---|---|---|"]
    for k, v in res.items():
        rows.append(f"| {k} | {v['macro_f1']:.3f} | {v['flag_vs_genuine_f1']:.3f} | {100 * v['genuine_false_alarm_rate']:.1f}% |")
    return "\n".join(rows)


def scam_table(res):
    rows = ["| System | Scam F1 | Precision | Recall |", "|---|---|---|---|"]
    for k, v in res.items():
        rows.append(f"| {k} | {v['scam_f1']:.3f} | {v['scam_precision']:.3f} | {v['scam_recall']:.3f} |")
    return "\n".join(rows)


def results_md(metrics):
    out = []
    for name, res in metrics.items():
        if name == "config":
            continue
        out.append(f"**{name}**\n\n" + (scam_table(res) if name.startswith("EMSCAD") else table(res)))
    return "\n\n".join(out)


def model_card(user, metrics, base):
    cfg = metrics.get("config", {})
    return f"""---
language: [en, hi]
license: apache-2.0
library_name: transformers
pipeline_tag: text-classification
tags: [job-scam-detection, fake-jobs, ghost-jobs, india, multi-label, hinglish]
datasets: [{user}/ghostjobs-in]
base_model: {base}
---

# 👻 Ghost Job Detector

Multi-label classifier that reads a job post, JD or recruiter message and flags four problems job seekers in India waste time on:

| Label | Meaning |
|---|---|
| `scam` | asks for money, too-good-to-be-true pay, hiring moved to WhatsApp/Telegram |
| `ghost` | no real vacancy: talent-pool / evergreen posts, months-old reposts |
| `harvesting` | collects Aadhaar, PAN, bank details or resumes for a database |
| `inflated` | contradictory or unrealistic JD, e.g. "freshers welcome, 5+ years required" |

Fine-tuned from [`{base}`](https://huggingface.co/{base}) on [GhostJobs-IN](https://huggingface.co/datasets/{user}/ghostjobs-in) plus real fraudulent posts from EMSCAD.
Trained on a free Kaggle T4 in {cfg.get('train_seconds', '?')} seconds ({cfg.get('epochs', '?')} epochs, {cfg.get('train_size', '?')} examples).

**Try it:** [Gradio demo](https://huggingface.co/spaces/{user}/ghost-job-detector), which also quotes the exact lines behind every flag.

## Usage

```python
from transformers import pipeline
clf = pipeline("text-classification", model="{user}/ghost-job-detector", top_k=None, function_to_apply="sigmoid")
clf("Freshers welcome! Minimum 5 years of experience required. Pay ₹1,999 registration fee on WhatsApp.")
```

## Evaluation

The synthetic test split is **template-disjoint**: every red-flag sentence, company blurb and apply line in it comes from wording never used in training.
The gold set is 48 posts written by hand, independently of the generator. "Shipped" is what the demo runs: the transformer's score boosted by transparent red-flag rules.

{results_md(metrics)}

## Limitations

- The synthetic data is generated from templates; real posts are messier. The hand-written gold set is small (48 posts).
- The red-flag rules were written by the same author as the gold set, so rule scores on gold are optimistic.
- A flag is a reason to verify, not proof of fraud. Always check the employer independently.
"""


def dataset_card(user):
    return f"""---
language: [en, hi]
license: cc-by-4.0
task_categories: [text-classification]
tags: [fake-jobs, job-scams, ghost-jobs, india, multi-label]
pretty_name: GhostJobs-IN
size_categories: [1K<n<10K]
---

# GhostJobs-IN

7,548 Indian job posts and recruiter messages labelled for four red flags: `scam`, `ghost`, `harvesting`, `inflated` (multi-label; all zeros = genuine).

| Split | Rows | Notes |
|---|---|---|
| train | 6,000 | composed from fragment pools (portal JDs and WhatsApp-style messages, English + Hinglish) |
| test | 1,500 | **template-disjoint**: red-flag sentences, blurbs and apply lines never appear in train |
| gold | 48 | hand-written, realistic posts, evaluation only |

Fields: `id, split, format (portal|message|handwritten), role, text, scam, ghost, harvesting, inflated`.

Built with `data/build_dataset.py` in the [Ghost Job Detector repo](https://github.com/sanjana-singamsetty/ghost-job-detector). All companies are fictional; phone numbers, emails and UPI IDs are randomly generated.
Model: [{user}/ghost-job-detector](https://huggingface.co/{user}/ghost-job-detector).
"""


def space_readme(user):
    return f"""---
title: Ghost Job Detector
emoji: 👻
colorFrom: indigo
colorTo: red
sdk: gradio
app_file: app.py
pinned: true
license: apache-2.0
short_description: Flags scam, ghost, data-harvesting and inflated job posts
models: [{user}/ghost-job-detector]
datasets: [{user}/ghostjobs-in]
---

Paste a job post or recruiter message; get a risk score, per-flag probabilities and the exact lines that triggered each flag.
"""


def build(model_dir, user, base, out="build"):
    metrics = json.load(open(os.path.join(model_dir, "metrics.json")))
    shutil.rmtree(out, ignore_errors=True)
    # model repo
    m = os.path.join(out, "model")
    shutil.copytree(model_dir, m)
    open(os.path.join(m, "README.md"), "w").write(model_card(user, metrics, base))
    # dataset repo
    d = os.path.join(out, "dataset")
    shutil.copytree(os.path.join(ROOT, "data", "ghostjobs_in"), os.path.join(d, "data"))
    open(os.path.join(d, "README.md"), "w").write(dataset_card(user))
    # space repo
    s = os.path.join(out, "space")
    os.makedirs(os.path.join(s, "models"))
    shutil.copy(os.path.join(ROOT, "app.py"), s)
    shutil.copytree(os.path.join(ROOT, "ghostjob"), os.path.join(s, "ghostjob"), ignore=shutil.ignore_patterns("__pycache__"))
    tf = os.path.join(model_dir, "tfidf_logreg.joblib")
    shutil.copy(tf if os.path.exists(tf) else os.path.join(ROOT, "models", "tfidf_logreg.joblib"), os.path.join(s, "models"))
    import sklearn
    open(os.path.join(s, "requirements.txt"), "w").write(f"torch\ntransformers>=4.40\nscikit-learn=={sklearn.__version__}\njoblib\n")
    open(os.path.join(s, "README.md"), "w").write(space_readme(user))
    return m, d, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/ghostjob-transformer")
    ap.add_argument("--base", default="google/muril-base-cased")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--user", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    user = args.user
    api = None
    if not args.dry_run:
        from huggingface_hub import HfApi
        api = HfApi(token=args.token)
        user = user or api.whoami()["name"]
    m, d, s = build(args.model_dir, user or "YOUR_HF_USERNAME", args.base)
    if args.dry_run:
        print("built", m, d, s)
        return
    model_id, data_id, space_id = f"{user}/ghost-job-detector", f"{user}/ghostjobs-in", f"{user}/ghost-job-detector"
    api.create_repo(model_id, exist_ok=True)
    api.upload_folder(folder_path=m, repo_id=model_id, commit_message="Ghost Job Detector model")
    api.create_repo(data_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=d, repo_id=data_id, repo_type="dataset", commit_message="GhostJobs-IN dataset")
    api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.add_space_variable(space_id, "MODEL_ID", model_id)
    api.upload_folder(folder_path=s, repo_id=space_id, repo_type="space", commit_message="Gradio demo")
    print(f"Model:   https://huggingface.co/{model_id}\nDataset: https://huggingface.co/datasets/{data_id}\nSpace:   https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
