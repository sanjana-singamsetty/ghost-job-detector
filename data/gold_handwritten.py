"""Hand-written evaluation set: 48 realistic posts written independently of the
generator templates (different wording, structure and length). Used only for
evaluation, never for training. Writes data/ghostjobs_in/gold.jsonl."""
import json
import os
import sys

S, G, H, I = "scam", "ghost", "harvesting", "inflated"

GOLD = [
    # ---------- genuine ----------
    ("We're hiring a Backend Engineer (Go) for our Bengaluru office. You'll own the ledger service that settles merchant payouts. 3-5 yrs experience with Go or Java, comfortable with Postgres. CTC 18-26 LPA. Apply on our careers page; we reply to everyone within 2 weeks.", []),
    ("Graduate Engineer Trainee, 2025 batch. B.E./B.Tech in Mechanical or Electrical. 12-month training programme at our Hosur plant, ₹4.8 LPA. Written test on 12 Jan, interviews on 14 Jan. No fees are charged at any stage.", []),
    ("Hi Ananya, I'm a recruiter at Fieldwise. Saw your analytics projects on GitHub. We have an open Data Analyst role (1-3 yrs, SQL + Python, ₹9-12 LPA, Pune hybrid). Here's the JD and apply link on our site if you're interested.", []),
    ("Accounts Executive needed for a CA firm in Ahmedabad. B.Com with 1-2 years experience in Tally, GST and TDS returns. Salary ₹2.6 - 3.2 LPA. Walk in with your resume Mon-Fri 11am-4pm at our office, Navrangpura.", []),
    ("Senior Product Designer, Remote (India). 6+ years designing B2B SaaS, strong portfolio with shipped work. You'll partner with 2 PMs and 12 engineers. ₹35-45 LPA + ESOPs. 4-step process: portfolio review, design exercise (paid), team chat, founder chat.", []),
    ("Internship: Content Writing (3 months, remote). Stipend ₹10,000/month. Students and fresh graduates welcome; send 2 writing samples through the application form. Final-year students can convert to full-time.", []),
    ("Customer Care Associate (Tamil + English), Chennai. Freshers welcome, 12th pass or graduate. Rotational shifts, cab provided. ₹18,500 in-hand. Interview: HR round, voice and accent test, ops round. Contact the HR desk at our Guindy office.", []),
    ("DevOps Engineer, Hyderabad. 4-7 years. AWS, Terraform, Kubernetes in production, on-call rotation once every 6 weeks. Budget 22-30 LPA. This role is open because our platform team is growing from 5 to 8 people.", []),
    ("Pharmacist wanted at our Kochi branch. D.Pharm/B.Pharm with valid registration. 0-2 years experience. ₹20,000-25,000/month. Please apply at the store or email the branch manager at kochi@medplusstore.in.", []),
    ("We are hiring 3 Sales Officers for two-wheeler loans in Jaipur. 1+ year in field sales, own bike and licence required. Fixed ₹22k + incentives. Interviews on Saturday at our branch, bring a copy of your resume. Note: we never ask for any payment.", []),
    ("ML Engineer (LLM infra). 3+ years building ML systems, PyTorch, serving with vLLM or Triton. Bengaluru, hybrid. ₹30-45 LPA. You'll reduce inference cost for our support copilot. Apply via LinkedIn Easy Apply or our site.", []),
    ("Library Assistant, Delhi University college. Contractual for 11 months, ₹25,000/month. B.Lib required. Application last date 10 Jan. Download the form from the college website and submit in person.", []),
    ("Junior QA Tester, freshers or up to 1 year. Manual testing basics, eagerness to learn Selenium. ₹3-4 LPA, Noida. Training provided for the first 6 weeks.", []),
    ("Hiring a part-time Hindi tutor for Class 8 student, Indiranagar, 3 evenings a week, ₹6,000/month. Message me if interested and we can set up a demo class.", []),
    # ---------- scam ----------
    ("Dear candidate, congratulations! You are shortlisted for Ground Staff at Indigo Airlines. Salary 38,000 + accommodation. Kindly deposit Rs 2,850 for the uniform and training kit to confirm your seat. Offer letter will be emailed after payment.", [S]),
    ("Part time job 🏠 Work from home. Just subscribe to YouTube channels & get paid ₹150 per task. Daily income 3000-8000. Interested people message on telegram @easyincome_tasks", [S]),
    ("Hello I am Riya from HR Team. We are offering online part-time job for Amazon product ratings. Salary will be credited daily. You just need a smartphone. Reply 'yes' to start.", [S]),
    ("TCS hiring for Data Entry, Work From Home. Salary ₹28,000/month. No interview. Register by paying ₹1,500 registration charges to our HR manager on GPay 98XXXXXX21. Limited seats.", [S]),
    ("Congratulations, your profile is selected at Infosys BPO as Process Associate. Please transfer refundable laptop security amount of 6,500 before joining date. Contact: infosys.hrteam2025@gmail.com", [S]),
    ("Earn ₹1 lakh per month from home! No experience, no qualification. Just invest ₹999 in our starter kit and start earning from day one. 100% genuine, government registered.", [S]),
    ("Govt job without exam! Railway TC / clerk posts. Direct appointment through our contact in the ministry. Processing charges ₹15,000 only. Call immediately.", [S]),
    ("Hi, I'm a hiring manager for a US company. You've been selected for a remote typing job, $25/hour. We'll send you a cheque for your equipment; deposit it and send back the balance to our vendor.", [S]),
    # ---------- ghost ----------
    ("Software Engineer - Pune. Posted 5 months ago · Reposted 2 weeks ago · 1,800+ applicants. We are always interested in meeting great engineers, even when we don't have a specific opening.", [G]),
    ("Join our talent network! We don't have an open role matching your profile today, but we'd love to have your resume for when something comes up in the next year.", [G]),
    ("Business Analyst (Multiple Positions). This requisition remains open year-round to support anticipated demand. Hiring decisions are subject to client project wins.", [G]),
    ("Senior Data Scientist. Posted 7 months ago. Hiring manager inactive. Applications continue to be accepted.", [G]),
    ("We are building a bench of Java developers for upcoming projects. No current vacancy; shortlisted profiles will be kept in our pool and contacted once a project is signed.", [G]),
    ("Marketing Manager role, open since March, reposted monthly. Start date and budget not finalised yet; team restructure in progress.", [G]),
    ("Pipeline requisition: Cloud Architect. This posting is used to collect interest for future openings and may not result in an interview.", [G]),
    # ---------- harvesting ----------
    ("Urgent requirement for Back Office Executive. Send your CV with Aadhaar, PAN, 10th & 12th marksheets and 2 passport photos to jobsdesk.india@gmail.com. Company details will be shared after shortlisting.", [H]),
    ("Interested candidates please fill the Google Form with name, DOB, phone, current CTC, expected CTC, notice period and Aadhaar number: bit.ly/hiring-form-25", [H]),
    ("We're a placement agency building a database for 500+ client companies across India. Upload your resume and all documents once and get calls for all suitable roles.", [H]),
    ("Comment your email ID below and drop 'interested' 👇 I'll personally share the JD and forward your profile to hiring managers.", [H]),
    ("For verification, please send a photo of your PAN card, your last 3 salary slips and a 6-month bank statement before we schedule the first interview.", [H]),
    ("Kindly share your resume along with your parents' names, home address and two references with phone numbers on WhatsApp 9XXXXXXX10 to be considered.", [H]),
    # ---------- inflated ----------
    ("Junior Web Developer (Freshers). Requirements: 5+ years of experience in React, Node, AWS and Kubernetes. Must have led a team.", [I]),
    ("Entry-level Data Scientist. PhD in ML preferred. 6 years of industry experience, publications at NeurIPS, and expert-level knowledge of Spark, Kafka, TensorFlow, PyTorch, Airflow, Snowflake, dbt and Tableau. Salary 3.5 LPA.", [I]),
    ("Internship - Marketing (unpaid). Candidates should have 3 years of brand management experience and a portfolio of national campaigns.", [I]),
    ("Office Assistant needed. Must handle accounts, HR, sales, admin, social media, video editing and website maintenance. 8+ years experience. ₹12,000/month.", [I]),
    ("Graduate trainee in finance, 2025 graduates only. Must have 4 years of experience in investment banking.", [I]),
    ("Fresher Android Developer. Minimum 6 years of Kotlin experience mandatory (Kotlin experience since 2016).", [I]),
    # ---------- mixed ----------
    ("Work from home data entry, freshers can apply, 5 years experience in typing required. Pay ₹2,000 registration to start. WhatsApp 7XXXXXXX45.", [S, I]),
    ("Hiring for airport jobs all over India! Send your Aadhaar, PAN, photo and ₹1,200 registration fee via UPI to confirm your interview. Direct joining.", [S, H]),
    ("We're always hiring! There may be no immediate opening, but please email your resume, current CTC, Aadhaar and PAN to careers.jobsplus@gmail.com for our database.", [G, H]),
    ("Associate Consultant (Fresher). 7+ years of SAP experience mandatory. This requisition is for future client requirements; no immediate opening.", [G, I]),
    ("Earn ₹50,000/month as a remote recruiter. Send your Aadhaar and bank details for salary account creation. Training fee ₹3,500.", [S, H]),
    ("Posted 6 months ago · Reposted. Junior analyst (entry level) with 5+ years of SQL experience. Always accepting applications.", [G, I]),
    ("Selected! Pay ₹999 for background verification and send your PAN and Aadhaar copy on WhatsApp to receive the offer letter.", [S, H]),
]


def main(out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "gold.jsonl"), "w") as f:
        for i, (text, labels) in enumerate(GOLD):
            row = dict(id=f"gold-{i:03d}", split="gold", format="handwritten", text=text, **{l: int(l in labels) for l in [S, G, H, I]})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("gold", len(GOLD))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/ghostjobs_in")
