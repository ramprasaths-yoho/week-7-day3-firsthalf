"""Synthetic company knowledge base with metadata.

Every chunk has: id, text, doc_type, department, year, confidentiality.
It deliberately contains OUTDATED versions of some policies (e.g. hr-leave-2022)
so that metadata filtering (year >= 2025) has something to remove, and
CONFIDENTIAL / RESTRICTED chunks so that access control has something to block.
"""
from typing import Dict, List


def _d(id, text, doc_type, department, year, confidentiality) -> Dict:
    return dict(id=id, text=text, doc_type=doc_type, department=department,
                year=year, confidentiality=confidentiality)


HANDWRITTEN: List[Dict] = [
    # ---------------- HR ----------------
    _d("hr-leave-2022", "Annual leave policy: employees receive 18 days of paid annual leave per calendar year. Unused leave expires at the end of the year and cannot be carried over.", "policy", "HR", 2022, "internal"),
    _d("hr-leave-2025", "Annual leave policy 2025: employees receive 24 days of paid annual leave per year, and up to 8 unused days can be carried over to the next year.", "policy", "HR", 2025, "internal"),
    _d("hr-wfh-2023", "Remote work: employees may work from home one day per week with manager approval.", "policy", "HR", 2023, "internal"),
    _d("hr-wfh-2025", "Remote work policy 2025: employees may work from home up to three days per week. Fully remote arrangements need VP approval.", "policy", "HR", 2025, "internal"),
    _d("hr-parental-2025", "Parental leave: 26 weeks of paid maternity leave and 4 weeks of paid paternity leave. Maternity leave can start two weeks before the due date.", "policy", "HR", 2025, "internal"),
    _d("hr-probation-2024", "Probation period for new joiners is three months. Confirmation depends on the manager's written review.", "policy", "HR", 2024, "internal"),
    _d("hr-review-2025", "Performance reviews are held twice a year, in June and December. Ratings use a scale of 1 to 5 and are discussed in a one-to-one meeting.", "policy", "HR", 2025, "internal"),
    _d("hr-salary-bands-2025", "Salary bands: an L3 engineer earns between 18 and 26 lakh INR per year. Band details must not be shared outside HR and management.", "report", "HR", 2025, "confidential"),
    _d("hr-exec-comp-2025", "Executive compensation: the CEO bonus target is 60 percent of base salary and is approved by the board only.", "report", "HR", 2025, "restricted"),
    # ---------------- IT ----------------
    _d("it-password-2021", "Password rules: passwords must be at least 8 characters long and must be changed every 90 days.", "policy", "IT", 2021, "internal"),
    _d("it-password-2025", "Password policy 2025: passwords must be at least 14 characters long and rotated every 180 days. Multi-factor authentication is mandatory for all accounts.", "policy", "IT", 2025, "internal"),
    _d("it-vpn-2024", "VPN access: connect to the company VPN client before opening internal tools. Contact the helpdesk on extension 4400 for connection problems.", "faq", "IT", 2024, "public"),
    _d("it-laptop-2025", "Laptop refresh cycle: company laptops are replaced every three years. Request a replacement through the IT portal.", "policy", "IT", 2025, "internal"),
    _d("it-incident-2025", "Security incident response: report any suspected security breach to the SOC within one hour. The SOC lead decides whether to isolate the affected machines.", "policy", "IT", 2025, "confidential"),
    _d("it-pentest-2025", "Penetration test findings: three critical vulnerabilities in the payments API remain unpatched. Fix deadline is end of quarter.", "report", "IT", 2025, "restricted"),
    # ---------------- Finance ----------------
    _d("fin-expense-2022", "Expense claims must be submitted within 60 days. Meals are reimbursed up to 1000 INR per day.", "policy", "Finance", 2022, "internal"),
    _d("fin-expense-2025", "Expense policy 2025: claims must be submitted within 30 days with original receipts. Meals are reimbursed up to 1500 INR per day.", "policy", "Finance", 2025, "internal"),
    _d("fin-travel-2025", "Air travel: economy class is used for flights shorter than six hours. Business class needs approval from the CFO.", "policy", "Finance", 2025, "internal"),
    _d("fin-budget-2026", "FY2026 budget: marketing spend is capped at 12 crore INR and the engineering hiring budget is 40 crore INR.", "report", "Finance", 2026, "confidential"),
    _d("fin-audit-2025", "Internal audit found irregularities in vendor payments worth 2.3 crore INR in the second quarter.", "report", "Finance", 2025, "restricted"),
    # ---------------- Legal ----------------
    _d("legal-nda-2025", "Vendor NDA rule: all vendors must sign a mutual NDA before any data is shared. An NDA stays valid for three years.", "policy", "Legal", 2025, "internal"),
    _d("legal-retention-2025", "Data retention: customer personal data is deleted 24 months after account closure, and deletion requests are completed within 30 days.", "policy", "Legal", 2025, "public"),
    _d("legal-litigation-2025", "Pending litigation: patent dispute with Zenith Corp, estimated exposure of 15 crore INR.", "report", "Legal", 2025, "restricted"),
    # ---------------- Sales ----------------
    _d("sales-discount-2025", "Discount approval: discounts above 15 percent need regional manager approval, and discounts above 25 percent need the VP of Sales.", "policy", "Sales", 2025, "internal"),
    _d("sales-commission-2025", "Sales commission is 8 percent of closed-won revenue and is paid quarterly.", "policy", "Sales", 2025, "internal"),
    _d("sales-pricing-2023", "Pricing: the Enterprise plan costs 900 USD per seat per year.", "faq", "Sales", 2023, "public"),
    _d("sales-pricing-2025", "Pricing 2025: the Enterprise plan costs 1100 USD per seat per year, billed annually.", "faq", "Sales", 2025, "public"),
    _d("sales-forecast-2026", "Sales forecast: the 2026 revenue target is 220 crore INR, with 40 percent expected from enterprise customers.", "report", "Sales", 2026, "confidential"),
]

# ---- filler chunks so the candidate pool is large enough for a real top-50 ----
_FILLER_TOPICS = {
    "HR": ["onboarding checklist", "offboarding steps", "training budget", "referral bonus",
           "grievance handling", "dress code", "festival holiday calendar", "wellness programme"],
    "IT": ["software installation", "printer setup", "email signature", "backup schedule",
           "guest wifi", "monitor requests", "badge access", "shared drive quotas"],
    "Finance": ["invoice processing", "vendor onboarding", "petty cash", "tax declaration",
                "payroll calendar", "asset tagging", "currency conversion", "year-end closing"],
    "Legal": ["trademark usage", "contract templates", "conflict of interest", "whistleblower channel",
              "export compliance", "licence review", "signing authority", "records archiving"],
    "Sales": ["lead qualification", "demo scheduling", "CRM hygiene", "territory planning",
              "renewal outreach", "partner programme", "proposal templates", "win-loss reviews"],
}
_FILLER_CONF = ["public", "internal", "internal", "confidential"]


def _filler() -> List[Dict]:
    out = []
    for dept, topics in _FILLER_TOPICS.items():
        for i, topic in enumerate(topics):
            out.append(_d(
                f"{dept.lower()}-misc-{i + 1}",
                f"{topic.capitalize()} guidance for the {dept} team: follow the standard checklist, "
                f"record the outcome in the shared tracker and escalate blockers to the team lead.",
                "memo", dept, 2023 + (i % 4), _FILLER_CONF[i % 4]))
    return out


DOCUMENTS: List[Dict] = HANDWRITTEN + _filler()

# 12 evaluation questions -> id of the chunk that answers them
QUESTIONS = [
    ("How many days of annual leave do I get and can I carry them over?", "hr-leave-2025"),
    ("How many days a week can I work from home?", "hr-wfh-2025"),
    ("How long is paid maternity leave?", "hr-parental-2025"),
    ("What is the minimum password length and how often must it be rotated?", "it-password-2025"),
    ("What should I do if I suspect a security breach?", "it-incident-2025"),
    ("Within how many days must expense claims be submitted?", "fin-expense-2025"),
    ("When can I fly business class?", "fin-travel-2025"),
    ("Do vendors need an NDA before we share data?", "legal-nda-2025"),
    ("Who must approve a 20 percent discount?", "sales-discount-2025"),
    ("How much does the Enterprise plan cost per seat?", "sales-pricing-2025"),
    ("How often are performance reviews held?", "hr-review-2025"),
    ("How often should laptops be replaced?", "it-laptop-2025"),
]


# ---------------------------------------------------------------------------
# HARD SET: near-miss distractors + paraphrased questions (little word overlap with
# the answer chunk). This is where a cross-encoder should beat plain hybrid search.
# ---------------------------------------------------------------------------
_HARD_DISTRACTORS = [
    _d("hr-sick-2025", "Sick leave: employees get 12 days of paid sick leave per year. A medical certificate is needed after two consecutive days off.", "policy", "HR", 2025, "internal"),
    _d("hr-encash-2025", "Leave encashment: unused earned leave above 30 days can be encashed once a year at the basic salary rate.", "policy", "HR", 2025, "internal"),
    _d("hr-homeoffice-2025", "Home office allowance: employees get a one-time 5000 INR allowance to buy a desk and chair for their home workspace.", "policy", "HR", 2025, "internal"),
    _d("hr-adoption-2025", "Adoption leave: employees who adopt a child receive 12 weeks of paid leave starting from the adoption date.", "policy", "HR", 2025, "internal"),
    _d("hr-midyear-2025", "Mid-year review preparation: the self-assessment form is due one week before the review meeting and is shared with the manager.", "memo", "HR", 2025, "internal"),
    _d("hr-promotion-2025", "Promotion cycle: promotions are decided in January, based on the December review rating and the manager's recommendation.", "policy", "HR", 2025, "internal"),
    _d("it-pwmanager-2025", "Password manager: the company provides a password manager. Never share your password over email or chat.", "faq", "IT", 2025, "public"),
    _d("it-phishing-2025", "Security awareness: an annual phishing test is run for all staff. Report suspicious emails to the helpdesk.", "memo", "IT", 2025, "internal"),
    _d("it-visitor-2025", "Visitor security: visitors must wear a badge, sign in at reception and be escorted at all times.", "policy", "IT", 2025, "public"),
    _d("it-encrypt-2025", "Laptop security: disk encryption is mandatory on every laptop. Report a lost laptop to the helpdesk within 24 hours.", "policy", "IT", 2025, "internal"),
    _d("it-accessories-2025", "Monitors, keyboards and other accessories are replaced every five years or when they stop working.", "policy", "IT", 2025, "internal"),
    _d("fin-portal-2025", "Expense report tool: submit claims in the Finance portal. Your line manager approves them before Finance pays out.", "faq", "Finance", 2025, "internal"),
    _d("fin-card-2025", "Corporate card: the monthly limit is 50000 INR and all card spend must be reconciled by the 5th of the next month.", "policy", "Finance", 2025, "internal"),
    _d("fin-hotel-2025", "Hotel booking: stay in hotels rated four stars or below, with a limit of 8000 INR per night.", "policy", "Finance", 2025, "internal"),
    _d("fin-insurance-2025", "Travel insurance: all international business trips are covered by the company's group travel insurance policy.", "policy", "Finance", 2025, "public"),
    _d("legal-empnda-2025", "Employee confidentiality: every employee signs a confidentiality agreement at joining and it stays in force after they leave.", "policy", "Legal", 2025, "internal"),
    _d("legal-vendorkyc-2025", "Vendor onboarding: new suppliers must provide a GST certificate, bank details and a signed code of conduct.", "policy", "Legal", 2025, "internal"),
    _d("sales-prepay-2025", "Prepay offer: customers who pay a full year upfront get 5 percent off the list price.", "faq", "Sales", 2025, "public"),
    _d("sales-reseller-2025", "Reseller programme: partners receive a 20 percent margin on every deal they close.", "policy", "Sales", 2025, "internal"),
    _d("sales-plans-2025", "Plans: the Starter plan costs 15 USD per seat per month and the Team plan costs 40 USD per seat per month.", "faq", "Sales", 2025, "public"),
    _d("sales-support-2025", "Premium support: the 24x7 support add-on costs 200 USD per seat per year for Enterprise customers.", "faq", "Sales", 2025, "public"),
]
DOCUMENTS = DOCUMENTS + _HARD_DISTRACTORS

QUESTIONS_HARD = [
    ("How much time off do staff get each year, and does leftover time roll over?", "hr-leave-2025"),
    ("Is it okay to log in from home most of the week?", "hr-wfh-2025"),
    ("What time away from work is given to a new mother?", "hr-parental-2025"),
    ("What are the requirements for a valid login credential at the company?", "it-password-2025"),
    ("Someone may have broken into our systems - who do I tell and how fast?", "it-incident-2025"),
    ("What is the deadline for getting my spent money back from the company?", "fin-expense-2025"),
    ("Can I book a premium cabin for a long flight?", "fin-travel-2025"),
    ("What agreement must an outside supplier sign before receiving our information?", "legal-nda-2025"),
    ("A customer wants a fifth off the price - whose sign-off do I need?", "sales-discount-2025"),
    ("What is the yearly per-user fee for our top tier?", "sales-pricing-2025"),
    ("How frequently do managers evaluate their team members?", "hr-review-2025"),
    ("After how long does the company swap out my work computer?", "it-laptop-2025"),
]
