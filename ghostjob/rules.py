"""Transparent red-flag rules. Each rule returns evidence: the exact line that
triggered it plus a plain-English reason. Rules are also used as the keyword
baseline in evaluation."""
import re
from dataclasses import dataclass

FREE_MAIL = r"[\w.+-]+@(gmail|yahoo|outlook|hotmail|rediffmail|ymail)\.(com|in|co\.in)"
MONEY = r"(₹|rs\.?|inr|rupees?)\s?[\d,]+"


@dataclass
class Flag:
    label: str      # scam | ghost | harvesting | inflated
    rule: str       # short rule name
    reason: str     # human explanation
    evidence: str   # the offending sentence
    weight: float   # how strongly this rule alone implies the label


def sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip(" •-*\t") for p in parts if len(p.strip(" •-*\t")) > 3]


def _years(s):
    """Largest 'N years' requirement in a sentence, or 0."""
    m = re.findall(r"(\d{1,2})\s*(?:\+|-\s*\d{1,2})?\s*\+?\s*(?:yrs?|years?)", s, re.I)
    return max([int(x) for x in m], default=0)


RULES = [
    # (label, name, regex, reason, weight)
    ("scam", "upfront-fee", rf"(registration|processing|training|security|verification|onboarding|joining|consultancy|uniform|medical)\s*(fee|charges?|amount|deposit|kit)|(pay|deposit|transfer|send|invest(ment)?)\b.{{0,40}}{MONEY}|{MONEY}.{{0,40}}(fee|charges|deposit|to confirm|to block|to start)",
     "Asks the candidate to pay money. Genuine employers never charge candidates to apply, interview or join.", 0.9),
    ("scam", "off-platform-chat", r"(whats\s?app|telegram|t\.me/|dm to join|reply\s+'?yes)",
     "Moves hiring to WhatsApp/Telegram chat instead of an official process.", 0.45),
    ("scam", "too-good-pay", r"(earn|income|payout).{0,40}(per (day|week)|daily|/day|from (home|mobile))|(like|subscribe|rate|rating).{0,30}(videos?|channels?|hotels?|products?)|no (interview|experience|qualification)",
     "Promises easy money for trivial tasks or skips any real selection.", 0.7),
    ("scam", "free-email-recruiter", FREE_MAIL,
     "Uses a free personal email address instead of a company domain.", 0.3),
    ("scam", "pressure", r"(limited seats|hurry|only \d+ (seats|vacancies)|immediate joining|instant joining|within 24 hours|direct (joining|appointment))",
     "Creates urgency to stop you from checking the company.", 0.35),
    ("ghost", "stale-post", r"posted\s+(\d{2,3}\s+days|\d+\s+months?)\s+ago|reposted|open since|hiring manager inactive|last activity.{0,30}months",
     "The listing is old or repeatedly reposted, a common sign there is no live vacancy.", 0.6),
    ("ghost", "no-vacancy", r"(talent (pipeline|pool|community|network|bench)|future (roles|openings|requirements|projects)|no (immediate|current) (opening|vacanc)|evergreen|keep your (profile|resume) on file|(always|continuously) (hiring|on the lookout|interested|accepting)|rolling basis|as and when|year-round|on hold|bench of|may not result|does not (guarantee|correspond))",
     "Says outright that there may be no actual opening.", 0.8),
    ("ghost", "undecided", r"(timeline|start date|budget).{0,25}(to be decided|tbd|not finali[sz]ed|depends on|flexible, depends)",
     "Basic details like timeline or budget are not decided.", 0.5),
    ("harvesting", "id-documents", r"(aadha?ar|\bpan\s*(card|copy|number|no\.?)\b|passport|voter id|\buan\b|date of birth|\bdob\b|father'?s name|parents'? names|marital status|selfie)",
     "Asks for identity documents or personal details before any interview.", 0.75),
    ("harvesting", "financial-docs", r"(bank (details|statement|account)|salary slips?|payslips?|current ctc.{0,40}(aadha?ar|pan|bank))",
     "Asks for bank or salary documents up front.", 0.7),
    ("harvesting", "resume-database", r"(database|partner companies|multiple clients|all (current and )?future openings|comment.{0,20}(interested|email)|drop your (cv|number)|forms\.gle|google form|bit\.ly)",
     "Collects resumes into a database or form rather than for a specific role.", 0.6),
    ("harvesting", "hidden-employer", r"(company (name|details) (will be )?(disclosed|shared) after|name disclosed after|confidential client|reputed mnc)",
     "Hides who the employer is while collecting your details.", 0.45),
]

FRESHER = r"\b(fresher|fresh graduate|entry[- ]level|0\s*-\s*1 years|0 years|trainee|intern(ship)?|pass[- ]outs?|recent graduates?|junior|apprentice(ship)?|campus hiring)\b"


def check_inflated(text):
    flags = []
    sents = sentences(text)
    fresher_s = next((s for s in sents if re.search(FRESHER, s, re.I)), None)
    big = [(s, _years(s)) for s in sents if _years(s) >= 3]
    if fresher_s and big:
        s, n = max(big, key=lambda x: x[1])
        if s != fresher_s or re.search(FRESHER, s, re.I):
            flags.append(Flag("inflated", "fresher-vs-experience",
                              f"Calls itself fresher/entry-level but demands {n}+ years of experience.", f"{fresher_s} … {s}" if s != fresher_s else s, 0.9))
    for s in sents:
        skills = len(re.findall(r",", s))
        if skills >= 9 and re.search(r"(expert|must know|knowledge of|proficien)", s, re.I):
            flags.append(Flag("inflated", "skill-laundry-list", "Lists an unrealistic number of skills for one person.", s, 0.6))
        if re.search(r"(in one person|single-handedly|24x7|work-life balance not)", s, re.I):
            flags.append(Flag("inflated", "unrealistic-scope", "Expects one person to do several full-time jobs or be always available.", s, 0.6))
        n = _years(s)
        low_pay = re.search(r"(₹|rs\.?)\s?(1[0-5],000|[5-9],000|2\.4 lpa|2\.\d lpa|3\.5 lpa)|unpaid", s, re.I)
        if n >= 5 and low_pay:
            flags.append(Flag("inflated", "pay-mismatch", f"Asks for {n}+ years but the pay is entry-level or unpaid.", s, 0.6))
        if re.search(r"phd.{0,40}(data entry|assistant|intern)|(data entry|assistant).{0,40}phd", s, re.I):
            flags.append(Flag("inflated", "over-qualified", "Degree requirement far above the role.", s, 0.5))
    return flags


def run_rules(text):
    flags = []
    sents = sentences(text)
    for label, name, pattern, reason, w in RULES:
        rx = re.compile(pattern, re.I)
        for s in sents:
            if rx.search(s):
                # "we never charge a fee" is a positive sign, not a scam
                if label == "scam" and re.search(r"(never|not|no)\s+(ask|charge|take)", s, re.I):
                    continue
                flags.append(Flag(label, name, reason, s, w))
                break
    flags += check_inflated(text)
    return flags


def rule_scores(text):
    """Noisy-OR of rule weights per label (used as the keyword baseline)."""
    out = {"scam": 0.0, "ghost": 0.0, "harvesting": 0.0, "inflated": 0.0}
    for f in run_rules(text):
        out[f.label] = 1 - (1 - out[f.label]) * (1 - f.weight)
    return out
