"""Build GhostJobs-IN: a multi-label dataset of Indian job posts.

Labels (multi-label, an empty set means a genuine post):
  scam        - asks for money, too-good-to-be-true pay, off-platform (WhatsApp/Telegram) hiring
  ghost       - no real vacancy: evergreen/talent-pool posts, months-old reposts, "future requirements"
  harvesting  - collects personal data (Aadhaar, PAN, bank details, CTC) or resumes for a database
  inflated    - contradictory or unrealistic requirements ("fresher, 5 years experience")

Usage: python build_dataset.py --out data/ghostjobs_in --n-train 6000 --n-test 1500
The test split is "template-disjoint": every signal sentence, company blurb and
apply line in test comes from a pool half that the train split never uses.
"""
import argparse
import json
import os
import random
import re
import string

import fragments as F

LABELS = ["scam", "ghost", "harvesting", "inflated"]

LABEL_SETS = [  # (labels, weight)
    ((), 0.36), (("scam",), 0.14), (("ghost",), 0.14), (("harvesting",), 0.11), (("inflated",), 0.12),
    (("scam", "harvesting"), 0.06), (("ghost", "inflated"), 0.03), (("ghost", "harvesting"), 0.02), (("scam", "inflated"), 0.02),
]


class Pools:
    def __init__(self, part):
        s = lambda pool, off=0: F.split_pool(pool, part, off)
        self.blurb = s(F.COMPANY_BLURB)
        self.apply = s(F.APPLY_LEGIT, 1)
        self.scam = s(F.SCAM)
        self.ghost = s(F.GHOST, 1)
        self.harvest = s(F.HARVEST, 2)
        self.inflated = s(F.INFLATED)
        self.inflated_solo = s(F.INFLATED_SOLO, 1)
        self.openers = s(F.MSG_OPENERS)
        self.benefits = s(F.BENEFITS, 2)
        self.prefix = s(F.COMPANY_PREFIX)
        self.freemail_users = s(F.FREEMAIL_USERS)
        self.names = s(F.NAMES, 1)
        # legit experience/salary lines: split each level
        self.exp = F.EXP_LEGIT  # neutral context: shared across splits
        self.sal = F.SALARY_LEGIT


def phone(r):
    return f"{r.choice('6789')}{r.randint(100000000, 999999999)}"


def fill(text, r, ctx):
    vals = dict(
        fee=r.choice(["499", "999", "1,499", "1,999", "2,500", "3,000", "4,999", "5,500", "8,000", "12,000"]),
        big=r.choice(["35,000", "50,000", "75,000", "1,20,000", "60,000", "45,000", "90,000"]),
        small=r.choice(["1,500", "2,000", "3,000", "800", "1,200", "2,500"]),
        phone=phone(r), tg=r.choice(["jobs_daily_pay", "wfh_india_tasks", "earnhub247", "hiringdesk_in", "taskpay_official"]),
        upi=f"{r.choice(['hrdesk', 'jobs', 'payroll', 'verify'])}{r.randint(10, 999)}@{r.choice(['ybl', 'okaxis', 'paytm', 'oksbi'])}",
        name=r.choice(ctx["names"]), freemail=ctx["freemail"],
        old=str(r.choice([45, 60, 75, 90, 120, 150, 180, 240, 365])), month=r.choice(F.MONTHS),
        code="".join(r.choices(string.ascii_letters + string.digits, k=10)),
        n=str(r.choice([3, 4, 5, 6, 7, 8, 10])), skill=ctx["skills"][0], skill2=ctx["skills"][1 % len(ctx["skills"])],
        skill3=ctx["skills"][2 % len(ctx["skills"])], role=ctx["role"], company=ctx["company"], domain=ctx["domain"],
        skills_long=", ".join(r.sample(sum((v["skills"] for v in F.ROLES.values()), []), 14)),
        new_tech=r.choice(F.NEW_TECH), close_date=r.choice(["31 Dec", "15 Jan", "10 Jan", "20 Dec"]),
    )
    vals["m"] = str(int(vals["n"]) + r.choice([2, 3, 5]))
    return text.format(**vals)


def make_post(r, pools, labels):
    role = r.choice(list(F.ROLES))
    rd = F.ROLES[role]
    company = f"{r.choice(pools.prefix)} {r.choice(F.COMPANY_SUFFIX)}"
    domain = re.sub(r"[^a-z]", "", company.lower().split()[0]) + r.choice([".com", ".in", ".co.in", ".io"])
    city = r.choice(F.CITIES)
    ctx = dict(role=role, company=company, domain=domain, skills=r.sample(rd["skills"], min(4, len(rd["skills"]))), names=pools.names,
               freemail=f"{r.choice(pools.freemail_users)}{r.randint(1, 999)}@{r.choice(F.FREEMAIL_DOMAINS)}")
    labels = set(labels)
    level = "fresher" if "inflated" in labels and r.random() < 0.7 else r.choice(["fresher", "mid", "mid", "senior"])

    signals = []
    if "scam" in labels:
        signals += r.sample(pools.scam, r.choice([1, 2, 2, 3]))
    if "ghost" in labels:
        signals += r.sample(pools.ghost, r.choice([1, 2, 2]))
    if "harvesting" in labels:
        signals += r.sample(pools.harvest, r.choice([1, 1, 2]))
    inflated_lines = []
    if "inflated" in labels:
        if r.random() < 0.65:
            a, b = r.choice(pools.inflated)
            inflated_lines = [a, b]
        else:
            inflated_lines = r.sample(pools.inflated_solo, r.choice([1, 2]))
    signals = [fill(s, r, ctx) for s in signals]
    inflated_lines = [fill(s, r, ctx) for s in inflated_lines]

    # message style is common for scams/harvesting, rare for genuine posts
    msg_prob = 0.15 if not labels else (0.6 if labels & {"scam", "harvesting"} else 0.25)
    if r.random() < msg_prob:
        lines = [fill(r.choice(pools.openers), r, ctx), f"Role: {role} | Location: {r.choice([city, 'Work from home', 'Remote / Pan India'])}"]
        if not labels or r.random() < 0.4:
            lines.append(f"Company: {company}" if labels else f"I'm a recruiter at {company}. " + fill(r.choice(pools.blurb), r, ctx))
        if not labels:
            lines += [r.choice(pools.exp[level]), r.choice(pools.sal[level]), fill(r.choice(pools.apply), r, ctx)]
        else:
            lines += inflated_lines + signals
            if r.random() < 0.3:
                lines.append(r.choice(pools.sal[level]))
        body = lines[:2] + r.sample(lines[2:], len(lines) - 2)
        text = "\n".join(body)
        fmt = "message"
    else:
        lines = [f"{role} - {company} - {city}"]
        if not labels & {"scam", "harvesting"} or r.random() < 0.5:
            lines.append(fill(r.choice(pools.blurb), r, ctx))
        else:
            lines.append(r.choice(["A reputed MNC is hiring.", "Leading company in the industry.", "Our client is a well-known organisation.", "Top company, name disclosed after selection."]))
        duties = r.sample(rd["duties"], min(r.randint(2, 4), len(rd["duties"])))
        lines.append("What you will do: " + "; ".join(duties) + ".")
        req = [r.choice(pools.exp[level])] if not inflated_lines or r.random() < 0.3 else []
        req += inflated_lines
        req.append("Skills: " + ", ".join(ctx["skills"]) + ".")
        lines.append("Requirements: " + " ".join(req))
        if r.random() < 0.8:
            lines.append(r.choice(pools.sal[level]))
        if r.random() < 0.6:
            lines.append("Benefits: " + " ".join(r.sample(pools.benefits, r.randint(1, 3))))
        if not labels & {"scam", "harvesting"} or r.random() < 0.3:
            lines.append(fill(r.choice(pools.apply), r, ctx))
        # signals go in random positions after the title
        for s in signals:
            lines.insert(r.randint(1, len(lines)), s)
        if "ghost" not in labels and r.random() < 0.5:
            lines.append(r.choice(F.POSTED_FRESH))
        text = "\n".join(lines)
        fmt = "portal"

    # light noise
    if r.random() < 0.1:
        text = text.upper() if r.random() < 0.3 else text.replace(". ", ".\n")
    if r.random() < 0.15:
        text = re.sub(r"\n", r.choice(["\n• ", "\n- ", "\n"]), text)
    return dict(text=text, format=fmt, role=role, **{l: int(l in labels) for l in LABELS})


def build(n, part, seed):
    r = random.Random(seed)
    pools = Pools(part)
    sets, weights = zip(*LABEL_SETS)
    rows, seen = [], set()
    while len(rows) < n:
        labels = r.choices(sets, weights)[0]
        row = make_post(r, pools, labels)
        if row["text"] in seen:
            continue
        seen.add(row["text"])
        row["id"] = f"{part}-{len(rows):05d}"
        row["split"] = part
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/ghostjobs_in")
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-test", type=int, default=1500)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for part, n, seed in [("train", args.n_train, 13), ("test", args.n_test, 7)]:
        rows = build(n, part, seed)
        with open(os.path.join(args.out, f"{part}.jsonl"), "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts = {l: sum(r_[l] for r_ in rows) for l in LABELS}
        counts["genuine"] = sum(all(r_[l] == 0 for l in LABELS) for r_ in rows)
        print(part, len(rows), counts)


if __name__ == "__main__":
    main()
