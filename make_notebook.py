"""Generates notebooks/ghost-job-detector-kaggle.ipynb."""
import json
import os

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# 👻 Ghost Job Detector: build, fine-tune and release

Job seekers in India lose money and months to **fake, ghost, data-harvesting and inflated job posts**. This notebook:

1. Loads **GhostJobs-IN**, a dataset I created: 7,548 labelled job posts and recruiter messages (English + Hinglish), with a template-disjoint test split and a hand-written gold set.
2. Adds real fraudulent posts from **EMSCAD** (*Real or Fake Job Posting* dataset).
3. Fine-tunes **Google MuRIL** (a BERT model pre-trained on 17 Indian languages and their transliterations) for 4-label classification on a free T4.
4. Compares it with keyword rules and a TF-IDF model.
5. Releases the model, dataset and a Gradio demo to Hugging Face.

**Before running:** Settings → Accelerator **GPU T4**, Internet **on**; Add-ons → Secrets → `HF_TOKEN` (a Hugging Face *write* token). Add the inputs *ghostjobs-in* (this project's code + data) and *real-or-fake-fake-jobposting-prediction*.""")

code("""import glob, os, shutil, subprocess, sys
# latest code from GitHub; fall back to the attached ghostjobs-in dataset if there's no internet
shutil.rmtree('/kaggle/working/gjd', ignore_errors=True)
r = subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/sanjana-singamsetty/ghost-job-detector', '/kaggle/working/gjd'])
if r.returncode != 0:
    src = glob.glob('/kaggle/input/**/ghostjob/rules.py', recursive=True)
    shutil.copytree(os.path.dirname(os.path.dirname(src[0])), '/kaggle/working/gjd', dirs_exist_ok=True)
os.chdir('/kaggle/working/gjd'); sys.path.insert(0, '/kaggle/working/gjd')
emscad = (glob.glob('/kaggle/input/**/fake_job_postings.csv', recursive=True) or [''])[0]
print('code at', os.getcwd(), '| EMSCAD:', emscad or 'not attached (training on GhostJobs-IN only)')
!nvidia-smi --query-gpu=name,memory.total --format=csv""")

md("## 1. The dataset: GhostJobs-IN")
code("""import pandas as pd
splits = {s: pd.read_json(f'data/ghostjobs_in/{s}.jsonl', lines=True) for s in ['train', 'test', 'gold']}
labels = ['scam', 'ghost', 'harvesting', 'inflated']
stats = pd.DataFrame({s: {**{l: int(d[l].sum()) for l in labels}, 'genuine': int((d[labels].sum(1) == 0).sum()), 'total': len(d)} for s, d in splits.items()}).T
display(stats)
for _, r in splits['train'].sample(3, random_state=3).iterrows():
    print({l: r[l] for l in labels}); print(r.text); print('-' * 80)""")

md("""## 2. Fine-tune MuRIL (≈10 min on a T4)
Uses a class-balanced loss (`pos_weight`) and a 10% validation split. If the model collapses (validation macro-F1 < 0.5) or can't be downloaded, it automatically falls back to multilingual DistilBERT in full precision.""")
code("""CANDIDATES = [('google/muril-base-cased', ['--fp16', '--lr', '2e-5', '--epochs', '4']),
              ('distilbert-base-multilingual-cased', ['--lr', '3e-5', '--epochs', '4'])]
for BASE, extra in CANDIDATES:
    shutil.rmtree('models/ghostjob-transformer', ignore_errors=True)
    p = subprocess.Popen([sys.executable, 'train_transformer.py', '--base', BASE, '--emscad', emscad, '--out', 'models/ghostjob-transformer',
                          '--bs', '16', '--max-len', '256'] + extra,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if 'Warning' not in line: print(line, end='')
    if p.wait() == 0:
        print('trained', BASE); break
    print(BASE, 'failed, trying next base model')""")

md("## 3. Results: rules vs TF-IDF vs fine-tuned transformer")
code("""import json
m = json.load(open('models/ghostjob-transformer/metrics.json'))
for name, res in m.items():
    if name == 'config': continue
    print(name); display(pd.DataFrame(res).T.round(3))""")

md("## 4. Try it: explanations quote the offending lines")
code("""from ghostjob import EnsembleBackend, GhostJobDetector, HFBackend, SklearnBackend
det = GhostJobDetector(EnsembleBackend(HFBackend('models/ghostjob-transformer'), SklearnBackend('models/ghostjob-transformer/tfidf_logreg.joblib')))
tests = [
  "Junior Data Analyst (Freshers welcome!) Minimum 5 years of experience in SQL and team management. Salary ₹2.4 LPA. Posted 4 months ago · Reposted.",
  "Aapka selection ho gaya hai! Joining ke liye ₹1,499 registration fees jama karein. Telegram join karo @wfh_india_tasks",
  "Send your CV with Aadhaar, PAN and bank statement to jobsdesk.india@gmail.com. Company name will be disclosed after shortlisting.",
  "Backend Engineer (Go), Bengaluru. 3-5 years with Go and Postgres. CTC ₹18-26 LPA. Two technical rounds. Apply on our careers page; we never charge any fee.",
]
for t in tests:
    rep = det.analyze(t)
    print(f'RISK {rep.risk_score}/100  {rep.verdict}')
    for f in rep.findings:
        print(f'  {f.title} ({f.probability:.0%})')
        for q, why in f.evidence: print(f'     "{q}"  <- {why}')
    print()""")

md("""## 5. Release to Hugging Face (model + dataset + in-browser demo)
The demo is a free static Space: a compact TF-IDF model and the same red-flag rules, ported to JavaScript (parity with sklearn checked to 1e-4).""")
code("""from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
base = m['config']['base']
!python export_web_model.py --emscad "{emscad}"
!python publish_hf.py --model-dir models/ghostjob-transformer --base {base}""")

md("""The Space builds in a few minutes. Model card, dataset card and demo all link to each other.

*Not legal advice: a flag is a reason to verify the employer, not proof of fraud. Report job fraud at cybercrime.gov.in or call 1930.*""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
os.makedirs("notebooks", exist_ok=True)
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open("notebooks/ghost-job-detector-kaggle.ipynb", "w"), indent=1, ensure_ascii=False)
print("ok")
