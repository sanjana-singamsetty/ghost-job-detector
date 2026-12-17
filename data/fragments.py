"""Fragment pools used to compose the GhostJobs-IN dataset.

Every pool is split into a TRAIN half and a TEST half (see `split_pool`) so the
held-out test set is built only from wording the model never saw in training.
All company names are fictional.
"""

ROLES = {
    "Software Engineer": dict(skills=["Python", "Java", "REST APIs", "SQL", "Git", "Docker", "microservices", "unit testing", "AWS", "Spring Boot", "Django", "system design"],
        duties=["build and maintain backend services", "write clean, tested code", "review pull requests from teammates", "work with product managers to scope features", "debug production issues", "improve API performance"]),
    "Data Analyst": dict(skills=["SQL", "Excel", "Power BI", "Tableau", "Python", "pandas", "statistics", "A/B testing", "Looker", "data cleaning"],
        duties=["build weekly business dashboards", "write SQL queries to answer stakeholder questions", "clean and validate data", "present insights to leadership", "track product KPIs", "automate recurring reports"]),
    "Frontend Developer": dict(skills=["React", "TypeScript", "JavaScript", "HTML", "CSS", "Next.js", "Redux", "Figma", "web performance", "accessibility"],
        duties=["build responsive user interfaces", "turn Figma designs into components", "improve page load times", "write component tests", "collaborate with designers", "maintain the design system"]),
    "Customer Support Executive": dict(skills=["communication", "English and Hindi", "CRM tools", "Zendesk", "email etiquette", "typing speed 30 wpm", "problem solving"],
        duties=["respond to customer queries over chat and email", "resolve order and refund issues", "escalate complex tickets", "maintain call notes in the CRM", "meet response-time targets"]),
    "Sales Executive": dict(skills=["B2B sales", "lead generation", "negotiation", "CRM", "cold calling", "Kannada or Tamil", "two-wheeler with licence"],
        duties=["visit retail outlets in the assigned territory", "generate new leads", "close deals and meet monthly targets", "maintain the sales pipeline", "build client relationships"]),
    "HR Recruiter": dict(skills=["sourcing", "Naukri and LinkedIn Recruiter", "screening", "stakeholder management", "MS Excel", "ATS tools"],
        duties=["source candidates for tech and non-tech roles", "screen resumes and schedule interviews", "coordinate with hiring managers", "manage offer roll-outs", "maintain hiring trackers"]),
    "Digital Marketing Executive": dict(skills=["SEO", "Google Ads", "Meta Ads", "content writing", "Google Analytics", "email marketing", "Canva"],
        duties=["run paid campaigns on Google and Meta", "write SEO blog content", "track campaign ROI", "manage social media calendars", "run email campaigns"]),
    "Machine Learning Engineer": dict(skills=["Python", "PyTorch", "scikit-learn", "MLOps", "feature engineering", "LLMs", "Docker", "Kubernetes", "SQL", "model monitoring"],
        duties=["train and deploy ML models", "build feature pipelines", "monitor model drift in production", "run offline experiments", "work with data engineers on pipelines"]),
    "Accountant": dict(skills=["Tally", "GST filing", "TDS", "MS Excel", "bank reconciliation", "accounts payable", "Zoho Books"],
        duties=["maintain books of accounts", "file monthly GST returns", "process vendor payments", "do bank reconciliations", "support statutory audits"]),
    "Business Development Associate": dict(skills=["communication", "inside sales", "CRM", "objection handling", "English fluency", "target orientation"],
        duties=["call inbound leads", "explain the product to parents and students", "convert leads into enrolments", "follow up with prospects", "update the CRM daily"]),
    "QA Engineer": dict(skills=["manual testing", "Selenium", "API testing", "Postman", "JIRA", "test case design", "regression testing", "Cypress"],
        duties=["write and execute test cases", "automate regression suites", "log and track defects", "test APIs with Postman", "sign off on releases"]),
    "Graphic Designer": dict(skills=["Photoshop", "Illustrator", "Figma", "typography", "branding", "motion graphics", "Canva"],
        duties=["design social media creatives", "create brand assets", "work on packaging designs", "collaborate with the marketing team", "prepare print-ready files"]),
    "Data Entry Operator": dict(skills=["typing speed", "MS Excel", "attention to detail", "basic computer knowledge", "English"],
        duties=["enter records into the internal system", "verify data accuracy", "maintain spreadsheets", "scan and file documents"]),
    "DevOps Engineer": dict(skills=["AWS", "Terraform", "Kubernetes", "CI/CD", "Linux", "Prometheus", "Bash", "Jenkins", "Helm"],
        duties=["manage cloud infrastructure", "maintain CI/CD pipelines", "set up monitoring and alerting", "handle on-call incidents", "automate deployments"]),
    "Product Manager": dict(skills=["product discovery", "roadmapping", "SQL", "stakeholder management", "user research", "PRD writing", "analytics"],
        duties=["own the roadmap for a product area", "talk to users every week", "write PRDs", "prioritise the backlog with engineering", "track feature adoption"]),
    "Content Writer": dict(skills=["English writing", "SEO", "research", "WordPress", "editing", "copywriting"],
        duties=["write blogs and landing page copy", "edit content from freelancers", "research industry topics", "optimise articles for search"]),
}

CITIES = ["Bengaluru", "Hyderabad", "Pune", "Chennai", "Gurugram", "Noida", "Mumbai", "Kolkata", "Ahmedabad", "Kochi", "Jaipur", "Indore",
          "Coimbatore", "Chandigarh", "Bhubaneswar", "Lucknow", "Nagpur", "Vizag", "Mysuru", "Thiruvananthapuram"]

COMPANY_PREFIX = ["Nimbus", "Tarang", "Vayu", "Kestrel", "Saarthi", "Brightpath", "Orbit", "Lumen", "Pragati", "Indus", "Neel", "Zephyr",
                  "Akshar", "Sundar", "Kavach", "Meru", "Arka", "Velocity", "Trident", "Banyan", "Peepal", "Ganga", "Sahyadri", "Coral",
                  "Quartz", "Harbor", "Tejas", "Ujjwal", "Kaveri", "Ember", "Navya", "Slate"]
COMPANY_SUFFIX = ["Technologies", "Labs", "Software Pvt Ltd", "Analytics", "Fintech", "Retail Pvt Ltd", "Health", "Logistics", "Solutions",
                  "EdTech", "Systems", "Foods", "Mobility", "Consulting LLP", "Digital", "Insurance Brokers"]

COMPANY_BLURB = [
    "{company} builds payments infrastructure used by over 40,000 small merchants across India.",
    "Founded in 2016, {company} is a Series B startup helping hospitals manage patient records.",
    "{company} is a 600-person logistics company running same-day delivery in 14 cities.",
    "{company} makes accounting software for small businesses and is profitable since 2021.",
    "We are {company}, a D2C brand selling home-grown snacks across 3,000 stores.",
    "{company} runs an online learning platform for engineering entrance exams.",
    "{company} is a mid-sized IT services firm with clients in BFSI and retail.",
    "{company} helps farmers sell produce directly to bulk buyers through our app.",
    "At {company}, we build fleet management tools for trucking companies.",
    "{company} is an insurance broking platform licensed by IRDAI.",
    "{company} builds HR and payroll software used by 2,500 companies.",
    "{company} is a bootstrapped SaaS company serving restaurants in South India.",
    "{company} operates EV charging stations along major highways.",
    "{company} is a diagnostics chain with 120 collection centres in North India.",
    "Since 2012, {company} has built supply chain software for FMCG distributors.",
    "{company} is a fintech lending platform regulated as an NBFC by RBI.",
    "{company} designs and manufactures smart energy meters in Pune.",
    "{company} runs a marketplace that connects home tutors with families.",
]

# ---------------- legit components ----------------
EXP_LEGIT = {
    "fresher": ["Experience: 0-1 years. Freshers are welcome to apply.", "This is an entry-level role; 2024 and 2025 graduates are encouraged to apply.",
                "No prior work experience required. Internship experience is a plus.", "Freshers with a relevant degree can apply.",
                "Experience: 0 to 2 years.", "Ideal for recent graduates looking for their first role."],
    "mid": ["Experience: 2-4 years in a similar role.", "You have 3+ years of hands-on experience.", "We are looking for someone with 2 to 5 years of relevant experience.",
            "Minimum 3 years of experience in a product company.", "Experience: 3-6 years.", "At least 2 years of professional experience."],
    "senior": ["Experience: 7-10 years, including team leadership.", "You have 8+ years of experience and have mentored engineers.",
               "Minimum 6 years of experience, with 2 years leading a team.", "Experience: 6-9 years in a senior role."],
}
SALARY_LEGIT = {
    "fresher": ["CTC: ₹3.5 - 5 LPA.", "Salary: ₹22,000 - ₹28,000 per month.", "Compensation: ₹4 - 6 LPA plus performance bonus.", "Stipend during probation ₹20,000/month, then ₹4.2 LPA."],
    "mid": ["CTC: ₹8 - 14 LPA based on experience.", "Salary range: ₹10 - 16 LPA.", "Compensation: ₹7 - 11 LPA plus ESOPs.", "Budget: up to ₹15 LPA."],
    "senior": ["CTC: ₹28 - 40 LPA.", "Compensation: ₹30 - 45 LPA plus ESOPs.", "Salary range: ₹25 - 35 LPA.", "Budget: ₹32 - 42 LPA, negotiable for the right candidate."],
}
APPLY_LEGIT = [
    "Apply through our careers page at careers.{domain}/jobs.", "Click 'Apply' on this listing; our team reviews every application within 10 working days.",
    "Send your resume to talent@{domain} with the role in the subject line.", "Apply via the link below. Shortlisted candidates will hear from us within two weeks.",
    "Interview process: one screening call, two technical rounds and a culture-fit chat.", "Please apply on our website. We do not charge any fee at any stage of hiring.",
    "Our hiring process has three rounds and usually closes within three weeks.", "Apply here. Note: {company} never asks candidates for money. Report any such request to hr@{domain}.",
    "Applications close on {close_date}.", "Selection process: online assessment, a technical interview and an HR discussion.",
]
BENEFITS = ["Health insurance for you and your family.", "Hybrid work: 3 days in office.", "Learning budget of ₹30,000 a year.", "PF, gratuity and 24 paid leaves.",
            "Free lunch and cab facility after 8 PM.", "Annual performance bonus.", "Five-day work week.", "Group term life insurance.", "Remote-first team with quarterly offsites."]
POSTED_FRESH = ["Posted 2 days ago.", "Posted today.", "Posted 5 days ago.", "Posted 1 week ago.", "Posted 3 days ago · 48 applicants.", "Posted yesterday."]

# ---------------- signal pools ----------------
SCAM = [
    "A refundable registration fee of ₹{fee} is required to confirm your interview slot.",
    "Pay ₹{fee} for the training kit and ID card before joining.",
    "Earn ₹{big} per week from home by liking YouTube videos and rating hotels.",
    "Contact our HR on WhatsApp at +91 {phone} for instant joining.",
    "Join our Telegram channel @{tg} to receive daily tasks and payments.",
    "Selected candidates must deposit ₹{fee} as security, refundable after 3 months.",
    "No interview! Direct joining with offer letter in 24 hours.",
    "Work just 2 hours a day and earn ₹{big} monthly. Limited seats!!",
    "This is a government-approved job under the Digital India scheme. Processing fee ₹{fee} only.",
    "Send ₹{fee} via UPI to {upi} to block your seat for the walk-in.",
    "Part-time typing job, payment daily in your bank account. Mobile is enough, no laptop needed.",
    "Offer from Amazon/Flipkart work-from-home team, guaranteed ₹{big} per month.",
    "Pay a one-time onboarding fee of ₹{fee} for laptop and software licences.",
    "Your profile has been selected for a high-paying role. Reply YES on WhatsApp to proceed.",
    "Investment of ₹{fee} required to unlock higher commission tasks.",
    "Contact Mr. {name} (HR Manager) directly at {freemail} for joining formalities.",
    "Hurry, only 7 vacancies left, joining bonus credited after paying the background verification fee of ₹{fee}.",
    "Daily payout of ₹{small} for simple copy-paste work. 100% genuine, no target.",
    "Interview will happen only over Telegram chat, no video call needed.",
    "Medical and verification charges of ₹{fee} must be paid before your offer letter is released.",
    "Earn up to ₹{big}/month as a product reviewer, just click on links and send screenshots.",
    "Students and housewives can earn ₹{small} per day from mobile, DM to join.",
    "Recruitment through our partner consultancy, consultancy charges ₹{fee} payable after selection call.",
    "Send ₹{fee} to the account given below for the airline ground staff training certificate.",
]
GHOST = [
    "We are always on the lookout for talented people. There may not be an opening right now, but we will keep your profile on file.",
    "This requisition is for building our talent pipeline for future roles.",
    "Posted {old} days ago · Reposted.",
    "We are continuously hiring for this position throughout the year.",
    "No immediate openings; selected profiles will be contacted when a position becomes available.",
    "This is an evergreen posting and does not correspond to a specific vacancy.",
    "Posted {old} days ago · Over 1,000 applicants.",
    "Hiring timeline: to be decided.",
    "Applications are reviewed on a rolling basis as and when business needs arise.",
    "This posting is for future requirements in our upcoming projects.",
    "We are expanding soon and collecting profiles in advance.",
    "Job ID repeatedly reposted since {month}.",
    "Position status: on hold, applications still accepted.",
    "Start date: flexible, depends on budget approval.",
    "Note: submitting an application does not guarantee that a vacancy exists.",
    "We keep this role open to understand the market for this skill set.",
    "Posted {old} days ago. Last activity by recruiter: 3 months ago.",
    "Openings across multiple teams, details will be shared once a requirement comes up.",
    "Join our talent community and we will reach out when the right role opens.",
    "Hiring for a confidential client; the role may or may not be filled this quarter.",
]
HARVEST = [
    "Send your updated resume along with Aadhaar card, PAN card, date of birth and a passport-size photo to {freemail}.",
    "Fill this Google Form with your full name, current CTC, expected CTC, Aadhaar number and bank details: forms.gle/{code}",
    "Mail your CV with your current salary slip, last 3 months bank statement and PAN copy to {freemail}.",
    "Share your resume, Aadhaar copy and father's name on WhatsApp at +91 {phone} for shortlisting.",
    "Candidates must upload scanned copies of all educational certificates, Aadhaar and PAN in the first step of the application.",
    "Before the interview, please share your date of birth, home address, marital status and a recent photograph.",
    "Drop your CV here; we are collecting resumes for multiple clients and roles.",
    "Send resumes to our database team at {freemail}. Your profile will be shared with 200+ partner companies.",
    "Please provide your PAN, Aadhaar and bank account number in the application for faster processing.",
    "Comment 'Interested' with your email ID and we will send the details.",
    "Register on our portal with your mobile number, OTP and personal details to see the job description.",
    "Share your profile with references' phone numbers and current employer HR contact.",
    "Upload your resume to our open database for all current and future openings across India.",
    "Attach a selfie holding your Aadhaar card for identity verification.",
    "Send your resume to {freemail}; company name will be disclosed after shortlisting.",
    "We need your current employer's payslips and offer letter copies as part of the first screening.",
    "Interested candidates, DM your number and email; we are building a candidate database for clients.",
    "Mention your UAN number and date of birth in the application form.",
]
INFLATED = [
    ("Freshers can apply.", "Minimum {n} years of experience in {skill} is mandatory."),
    ("This is an entry-level position.", "Must have {n}+ years of experience leading cross-functional teams."),
    ("Experience: 0-1 years.", "Should have shipped at least {n} large-scale products end-to-end."),
    ("Role: Junior {role} (Intern).", "Required: {n} years of experience and prior team management."),
    ("Fresh graduates welcome!", "Candidates must have {n}-{m} years of hands-on industry experience."),
    ("Ideal for 2025 pass-outs.", "Experience of {n}+ years in {skill} is a must."),
    ("Internship role, stipend based.", "Expected to architect systems and mentor a team of {n} engineers."),
    ("Entry level, freshers preferred.", "Need {n} years of experience in {skill}, {skill2} and {skill3}."),
    ("Trainee position.", "Must have managed client budgets of ₹10 crore and have {n}+ years of experience."),
    ("Graduate trainee, 0 years experience.", "Must hold {n} years of experience in a similar senior role."),
]
INFLATED_SOLO = [
    "Experience: {n}-{m} years. Salary: ₹12,000 - 15,000 per month.",
    "Must know {skills_long} and more.",
    "Required: {n}+ years of experience in {new_tech}, which was released last year.",
    "Unpaid internship; candidates must have {n} years of professional experience.",
    "Looking for a full-stack, DevOps, data science and UI/UX expert in one person.",
    "Expected to handle sales, accounts, HR and operations single-handedly as an Executive.",
    "Salary: ₹2.4 LPA fixed for {n}+ years of experience with team handling.",
    "Must be available 24x7 including weekends; work-life balance not guaranteed.",
    "PhD preferred for this data entry role, with {n} years of experience.",
    "Should be an expert in {skills_long}.",
]
NEW_TECH = ["Rust for frontend", "GPT-6 integration", "React 21", "Kubernetes 2.0", "Apple Vision Pro apps", "the latest LLM agents framework"]

FREEMAIL_USERS = ["hr.jobs", "careers.hiring", "recruit.team", "joboffer", "hrdesk", "placement.cell", "talent.hiring", "jobs.india", "selection.panel"]
FREEMAIL_DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "rediffmail.com", "hotmail.com"]
NAMES = ["Rahul Sharma", "Priya Verma", "Amit Kumar", "Neha Gupta", "Suresh Reddy", "Kavya Nair", "Vikram Singh", "Anjali Mehta"]
MONTHS = ["January", "March", "April", "June", "last year", "2024", "August"]

# Short message templates (WhatsApp / Telegram style forwards)
MSG_OPENERS = ["🔥 URGENT HIRING 🔥", "Hello dear candidate,", "Greetings from {company}!", "*Job Alert*", "Hi, we found your profile on Naukri.",
               "Dear Job Seeker,", "We are hiring!", "📢 Walk-in drive this Saturday", "Hi! Exciting opportunity for you.", "Good morning,"]


def split_pool(pool, part, seed_offset=0):
    """Deterministically split a list into train (2/3) and test (1/3) halves."""
    idx = [i for i in range(len(pool)) if ((i + seed_offset) % 3 == 2) == (part == "test")]
    return [pool[i] for i in idx]

# ---------------- extra paraphrases + Hinglish (added to widen wording diversity) ----------------
SCAM += [
    "Aapka selection ho gaya hai! Joining ke liye ₹{fee} registration fees jama karein.",
    "Ghar baithe kamayein ₹{big} mahina, sirf mobile chahiye. Abhi WhatsApp karein +91 {phone}.",
    "Kindly remit ₹{fee} towards document verification to receive your appointment letter.",
    "Guaranteed placement after paying the course fee of ₹{fee}.",
    "Salary will be paid in advance once you clear the ₹{fee} account activation charge.",
    "Just share screenshots of completed tasks and get ₹{small} credited instantly to your UPI.",
    "We need you to buy a starter pack worth ₹{fee}; the amount will be adjusted in your first salary.",
    "Selected for MNC job without any interview, confirm by paying token money ₹{fee}.",
    "Earn passive income ₹{big} per month, no skills or degree required.",
    "Your interview is fixed; pay the slot booking amount of ₹{fee} through the payment link we send on SMS.",
    "Prepaid task job: deposit ₹{fee} to unlock VIP tasks with 30% commission.",
    "Paise ki tension nahi, roz ka payment ₹{small} seedha bank mein. Telegram join karo @{tg}.",
    "Airport and railway jobs available all over India, hiring fee ₹{fee} payable to our agent.",
    "Visa and overseas job processing charges ₹{fee} payable before the interview with the employer.",
    "Earn by simply forwarding messages to your contacts, ₹{small} per day guaranteed.",
]
GHOST += [
    "Abhi koi vacancy nahi hai, lekin aap apna resume bhej sakte hain future ke liye.",
    "This listing will remain active for the entire year to capture interest.",
    "There are currently no positions available; profiles will be reviewed once headcount is approved.",
    "We are open to applications indefinitely for this role.",
    "Posted {old} days ago · Hiring status unknown.",
    "Headcount for this position has not been approved yet.",
    "This opening is perpetual and we hire as needs come up.",
    "We post this role to stay visible to candidates even when the team is full.",
    "Reposted every month since {month}; no interviews scheduled so far.",
    "The position may be filled internally; external applications are for our records.",
    "Requisition paused due to a hiring freeze, but you can still apply.",
    "Applications collected now will be considered in the next financial year.",
]
HARVEST += [
    "Apna resume, Aadhaar aur PAN ki photo WhatsApp karein +91 {phone} par.",
    "Send your CV, Aadhaar, PAN and a cancelled cheque to {freemail}.",
    "Provide your mother's maiden name and date of birth for profile creation.",
    "Fill in your details including bank IFSC and account number in this form: forms.gle/{code}",
    "We will forward your profile to hundreds of employers, so attach all ID proofs.",
    "Share your Aadhaar-linked mobile number and the OTP you receive to complete registration.",
    "Interested? Drop your full name, phone number, city and current salary in the comments.",
    "Kindly mail scanned copies of your passport, Aadhaar and educational certificates for pre-verification.",
    "Your details will be added to our candidate pool for all clients across sectors.",
    "Send your last 6 months salary slips and Form 16 to get shortlisted.",
    "Submit your resume and permanent address proof; the client's name is confidential.",
    "Attach PAN, Aadhaar, voter ID and two photographs along with your CV.",
]
INFLATED += [
    ("Freshers ke liye golden opportunity!", "Kam se kam {n} saal ka experience zaroori hai."),
    ("Open to recent graduates.", "Requires {n}+ years of managing P&L for a business unit."),
    ("Entry level opening.", "Candidates must bring {n}-{m} years of experience in {skill}."),
    ("Junior position, 0 years experience.", "Should have led at least {n} enterprise implementations."),
    ("Campus hiring for the 2025 batch.", "A minimum of {n} years of post-qualification experience is required."),
    ("This is an apprenticeship.", "Must have {n} years of experience as a team lead."),
]
INFLATED_SOLO += [
    "Stipend ₹5,000 per month for candidates with {n}+ years of experience.",
    "Must be a master of {skills_long}.",
    "Responsibilities include development, testing, deployment, design, sales support and HR coordination.",
    "Looking for a rockstar ninja who can do everything from coding to accounting.",
    "Expected to work 12-hour shifts six days a week with no overtime pay, {n} years experience required.",
    "Master's degree and {n} years of experience required for this receptionist role.",
]
