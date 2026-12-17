# 👻 Ghost Job Detector

**Paste a job post. Find out if it's a scam, a ghost job, a data grab or an inflated JD, with the exact lines that gave it away.**

[🤗 Live demo (runs in your browser)](https://huggingface.co/spaces/sanjana04/ghost-job-detector) · [🤗 Model](https://huggingface.co/sanjana04/ghost-job-detector) · [🤗 Dataset](https://huggingface.co/datasets/sanjana04/ghostjobs-in) · [Kaggle notebook](KAGGLE_NOTEBOOK_URL)

---

## Why

Indian job seekers send hundreds of applications into posts that were never real:

- **💸 Scams** that ask for a "refundable registration fee", move hiring to WhatsApp/Telegram, or pay ₹50,000 a week for liking videos. Job fraud is one of the most reported cyber-crime categories in India.
- **👻 Ghost jobs**: "always hiring" talent-pool posts and listings reposted for months with no real vacancy.
- **🪤 Resume / data harvesting**: "send your Aadhaar, PAN and bank statement to our Gmail, company name disclosed after shortlisting".
- **🎈 Inflated JDs**: "Freshers welcome! Minimum 5 years of experience." for ₹2.4 LPA.

Existing fake-job models answer one question (fraud yes/no) on 2014-era US data. Ghost Job Detector answers four, for the Indian market, including Hinglish recruiter messages, and **explains every flag by quoting the sentence that triggered it**.

## What it does

```
INPUT  Junior Data Analyst (Freshers welcome!) Minimum 5 years of experience in SQL...
       Salary: ₹2.4 LPA fixed. Posted 4 months ago · Reposted · 1,200+ applicants.

OUTPUT Risk 75/100 · 🟠 Likely a waste of your application
       🎈 Inflated JD (100%)  "Freshers welcome! … Minimum 5 years of experience"
                              → Calls itself fresher/entry-level but demands 5+ years.
       👻 Ghost job   (68%)   "Posted 4 months ago · Reposted · 1,200+ applicants."
                              → The listing is old or repeatedly reposted.
       What to do: check the company's careers page before tailoring an application.
```

## How it works

```mermaid
flowchart LR
    A[Job post / WhatsApp message] --> B[Fine-tuned MuRIL + TF-IDF<br/>ensemble, 4 sigmoid heads]
    A --> C[Red-flag rules<br/>quote offending lines]
    B --> D[Hybrid score<br/>noisy-OR]
    C --> D
    A --> E[Sentence-level model<br/>attribution]
    D --> F[Risk score 0-100<br/>+ verdict]
    C --> G[Evidence cards<br/>+ what to do]
    E --> G
```

1. **Model**: [Google MuRIL](https://huggingface.co/google/muril-base-cased) (BERT pre-trained on 17 Indian languages and their romanised forms, so it reads Hinglish), fine-tuned for multi-label classification on a free Kaggle T4 with a class-balanced loss, averaged with a TF-IDF + logistic regression model (which is strong on real EMSCAD scams).
2. **Rules**: 17 transparent red-flag detectors (upfront fee, off-platform chat, ID documents, talent-pool language, fresher-vs-years contradiction, pay mismatch…). Each returns the sentence it matched and a plain-English reason.
3. **Hybrid score**: `p = 1 − (1 − p_model)·(1 − 0.8·p_rules)`; the risk score is a weighted noisy-OR across labels (scams weigh most), with a soft threshold so low-confidence noise doesn't raise it.
4. **Explanations**: rule evidence first; if a flag fires without a rule hit, the model scores each sentence and quotes the most suspicious one.
5. **In-browser demo**: the Hugging Face Space is static. A compact TF-IDF model and the same rules are exported to JSON and run in JavaScript (`web/`), matching sklearn to 1e-4, so nothing you paste leaves your browser.

## The dataset: GhostJobs-IN (created for this project)

| Split | Rows | How it was made |
|---|---|---|
| train | 6,000 | composed from hand-written fragment pools: 16 roles, 20 Indian cities, fictional companies, portal JDs and WhatsApp-style messages, English + Hinglish, multi-label combinations |
| test | 1,500 | **template-disjoint**: every red-flag sentence, company blurb and apply line comes from a pool half that train never sees |
| gold | 48 | hand-written realistic posts, written separately from the generator, evaluation only |
| + EMSCAD | ~2,300 | real fraudulent/genuine posts from the public *Real or Fake Job Posting* dataset, added on Kaggle |

Labels: `scam`, `ghost`, `harvesting`, `inflated` (multi-label; all zeros = genuine). Hard negatives are included on purpose: genuine posts that say *"we never charge a fee"*, fresher roles with consistent 0-1 year requirements, senior roles with 8+ years.

Rebuild it: `python data/build_dataset.py && python data/gold_handwritten.py`

## Results

Lightweight baseline (CPU, trained in 30 s), from `train_baseline.py`:

| System | Test macro-F1 (unseen templates) | Gold macro-F1 (hand-written) | False alarms on genuine (test / gold) |
|---|---|---|---|
| Keyword rules only | 0.850 | 0.946 | 0.4% / 0.0% |
| TF-IDF + LogReg | 0.636 | 0.932 | 0.0% / 21.4% |
| TF-IDF + rules (hybrid) | **0.868** | 0.932 | 0.4% / 21.4% |

The bag-of-words model collapses on unseen wording (ghost F1 0.48, inflated 0.43): it memorises phrases instead of understanding them. That is the reason for fine-tuning a transformer. **Fine-tuned MuRIL results** (template-disjoint test, gold set, and scam detection on held-out real EMSCAD posts) are on the [model card](https://huggingface.co/sanjana04/ghost-job-detector).

Honest caveats: the rules and the gold set were written by the same person, so rule scores on gold are optimistic; synthetic posts are cleaner than real ones; a flag is a reason to verify, not proof of fraud.

## Run it

```bash
pip install -r requirements.txt
python data/build_dataset.py && python data/gold_handwritten.py   # dataset
python train_baseline.py                                          # TF-IDF model + baseline metrics
python train_transformer.py --emscad fake_job_postings.csv        # fine-tune (GPU recommended)
python app.py                                                     # Gradio demo on :7860 (full Python detector)
python export_web_model.py && (cd web && python -m http.server)    # in-browser demo on :8000
python publish_hf.py --model-dir models/ghostjob-transformer       # release to the Hub (needs HF_TOKEN)
```

Or open [`notebooks/ghost-job-detector-kaggle.ipynb`](notebooks/ghost-job-detector-kaggle.ipynb) on Kaggle and *Run All*: it trains, evaluates and publishes the model, dataset and Space.

## Repo layout

```
data/            fragments.py, build_dataset.py, gold_handwritten.py, ghostjobs_in/*.jsonl
ghostjob/        rules.py (red-flag detectors), detector.py (hybrid scoring + explanations)
train_baseline.py, train_transformer.py, publish_hf.py
app.py           Gradio demo
notebooks/       Kaggle notebook
results/         metrics
```

## Safety

If you've been asked to pay for a job, report it at [cybercrime.gov.in](https://cybercrime.gov.in) or call **1930**. All companies, phone numbers, emails and UPI IDs in the dataset are fictional or randomly generated.

Built for the HackCulture Adaptive Intelligence Challenge. Apache-2.0.
