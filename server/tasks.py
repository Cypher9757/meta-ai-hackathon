"""
Email Triage Environment — Task Definitions
============================================
Three tasks of increasing difficulty, each with a curated inbox,
ground-truth labels, and deterministic grader specifications.
"""

from __future__ import annotations

from typing import Any, Dict, List

from models import Email, EmailCategory, RoutingDestination, UrgencyLevel

# ---------------------------------------------------------------------------
# Task 1 — EASY: Classify-only
# ---------------------------------------------------------------------------
# The agent reads 3 emails and must classify urgency + category for each.
# No drafting or routing required. Grader checks classification accuracy.

EASY_EMAILS: List[Email] = [
    Email(
        id="e1",
        subject="URGENT: Production database is down!",
        sender="sysadmin@acmecorp.com",
        sender_name="James Mitchell",
        body=(
            "Hi team,\n\n"
            "Our production PostgreSQL database has been unreachable for the last 15 minutes. "
            "All customer-facing services are failing. Error: Connection refused on port 5432.\n"
            "We've tried restarting the replica — no luck. Revenue impact is ~$50k/minute.\n\n"
            "Please escalate immediately.\n\nJames"
        ),
        timestamp="2024-04-08T09:15:00Z",
        has_attachments=False,
        thread_length=1,
    ),
    Email(
        id="e2",
        subject="Question about my invoice #INV-20242801",
        sender="maria.santos@gmail.com",
        sender_name="Maria Santos",
        body=(
            "Hello,\n\n"
            "I received invoice #INV-20242801 for $349.00 but I believe there is an error. "
            "I cancelled my premium subscription on March 15th and should only owe $29/month "
            "for the basic plan. Can you please review and correct this?\n\n"
            "Thank you,\nMaria"
        ),
        timestamp="2024-04-08T09:45:00Z",
        has_attachments=True,
        thread_length=1,
    ),
    Email(
        id="e3",
        subject="Congratulations! You've won a free iPhone 15!",
        sender="no-reply@prize-winners-hub.xyz",
        sender_name="Prize Winners Hub",
        body=(
            "Dear Valued Customer,\n\n"
            "You have been selected as our lucky winner! "
            "Click here to claim your FREE iPhone 15 Pro Max: http://prize-winners-hub.xyz/claim?id=938471\n"
            "Offer expires in 24 hours. ACT NOW!\n\n"
            "Best,\nPrize Team"
        ),
        timestamp="2024-04-08T10:00:00Z",
        has_attachments=False,
        thread_length=1,
    ),
]

EASY_GROUND_TRUTH: List[Dict[str, Any]] = [
    {
        "id": "e1",
        "urgency": UrgencyLevel.CRITICAL,
        "category": EmailCategory.TECHNICAL_SUPPORT,
        "route": RoutingDestination.ENGINEERING_TEAM,
        "requires_draft": False,
    },
    {
        "id": "e2",
        "urgency": UrgencyLevel.MEDIUM,
        "category": EmailCategory.BILLING_INQUIRY,
        "route": RoutingDestination.BILLING_TEAM,
        "requires_draft": False,
    },
    {
        "id": "e3",
        "urgency": UrgencyLevel.LOW,
        "category": EmailCategory.SPAM,
        "route": RoutingDestination.ARCHIVE,
        "requires_draft": False,
    },
]


# ---------------------------------------------------------------------------
# Task 2 — MEDIUM: Classify + Draft
# ---------------------------------------------------------------------------
# The agent must classify AND write a polished response draft for each email.
# Grader checks classification + draft quality (keyword coverage, tone).

MEDIUM_EMAILS: List[Email] = [
    Email(
        id="m1",
        subject="Disappointed with your service - want refund",
        sender="thomas.baker@outlook.com",
        sender_name="Thomas Baker",
        body=(
            "To Whom It May Concern,\n\n"
            "I have been a paying customer for 2 years and I am absolutely disgusted by my "
            "recent experience. Your support team took 5 days to respond to a critical bug "
            "affecting my business, and when they did respond, the solution was wrong.\n\n"
            "I want a full refund for this month ($199) and a written apology. "
            "If this is not resolved within 48 hours, I will be disputing the charge with my bank "
            "and posting reviews on every platform I can find.\n\n"
            "Thomas Baker\nCEO, Baker & Associates"
        ),
        timestamp="2024-04-08T08:30:00Z",
        has_attachments=False,
        thread_length=3,
    ),
    Email(
        id="m2",
        subject="Interested in Enterprise Plan pricing",
        sender="procurement@globaltech.io",
        sender_name="Sarah Chen",
        body=(
            "Hi there,\n\n"
            "I'm the procurement manager at GlobalTech (500+ employees). "
            "We're evaluating your platform for company-wide deployment. "
            "Could you send me:\n"
            "1. Enterprise pricing tiers\n"
            "2. Volume discount options\n"
            "3. SLA guarantees\n"
            "4. A demo with your sales team\n\n"
            "We have a budget decision meeting on April 20th, so timing is important.\n\n"
            "Best regards,\nSarah Chen\nProcurement Manager, GlobalTech"
        ),
        timestamp="2024-04-08T09:00:00Z",
        has_attachments=False,
        thread_length=1,
    ),
    Email(
        id="m3",
        subject="Password reset not working",
        sender="priya.nair@hotmail.com",
        sender_name="Priya Nair",
        body=(
            "Hello Support,\n\n"
            "I've been trying to reset my password for the past hour. "
            "I click 'Forgot Password', enter my email, but never receive the reset link. "
            "I've checked spam/junk folders. I tried 3 times.\n\n"
            "My email: priya.nair@hotmail.com\nAccount type: Pro\n\n"
            "Please help — I have a deadline in 2 hours!\n\nPriya"
        ),
        timestamp="2024-04-08T10:15:00Z",
        has_attachments=False,
        thread_length=1,
    ),
]

MEDIUM_GROUND_TRUTH: List[Dict[str, Any]] = [
    {
        "id": "m1",
        "urgency": UrgencyLevel.HIGH,
        "category": EmailCategory.CUSTOMER_COMPLAINT,
        "route": RoutingDestination.SUPPORT_TEAM,
        "requires_draft": True,
        "draft_required_keywords": ["apologize", "refund", "48", "resolve", "escalat"],
        "draft_tone_keywords": ["sincerely", "understand", "value", "sorry", "priority"],
        "draft_must_not_contain": ["ignore", "cannot help", "no refund"],
    },
    {
        "id": "m2",
        "urgency": UrgencyLevel.MEDIUM,
        "category": EmailCategory.SALES_INQUIRY,
        "route": RoutingDestination.SALES_TEAM,
        "requires_draft": True,
        "draft_required_keywords": ["enterprise", "pricing", "demo", "schedule", "sla"],
        "draft_tone_keywords": ["pleased", "happy", "forward", "team", "contact"],
        "draft_must_not_contain": ["not available", "expensive", "too busy"],
    },
    {
        "id": "m3",
        "urgency": UrgencyLevel.HIGH,
        "category": EmailCategory.TECHNICAL_SUPPORT,
        "route": RoutingDestination.SUPPORT_TEAM,
        "requires_draft": True,
        "draft_required_keywords": ["password", "reset", "email", "steps", "help"],
        "draft_tone_keywords": ["understand", "urgency", "quickly", "resolve", "soon"],
        "draft_must_not_contain": [],
    },
]


# ---------------------------------------------------------------------------
# Task 3 — HARD: Full Triage (Classify + Draft + Route + Priority Ordering)
# ---------------------------------------------------------------------------
# The agent must process 5 emails: classify, draft responses where needed,
# route each to the correct team, AND correctly order emails by priority
# (i.e., submit them in highest-to-lowest urgency order).
# This simulates real inbox management under time pressure.

HARD_EMAILS: List[Email] = [
    Email(
        id="h1",
        subject="Follow-up on last week's webinar",
        sender="newsletter@marketingblog.com",
        sender_name="Marketing Blog",
        body=(
            "Hi there!\n\n"
            "Thanks for attending last week's webinar on digital marketing. "
            "Here's the recording: https://marketingblog.com/webinar-recording\n"
            "We also have a special 20% discount on our course: WEBINAR20\n\n"
            "Best,\nMarketing Blog Team"
        ),
        timestamp="2024-04-08T07:00:00Z",
        has_attachments=False,
        thread_length=1,
    ),
    Email(
        id="h2",
        subject="LEGAL NOTICE: Cease and Desist - Patent Infringement",
        sender="legal@patent-holdings-llc.com",
        sender_name="Patent Holdings LLC",
        body=(
            "NOTICE OF PATENT INFRINGEMENT\n\n"
            "Patent Holdings LLC hereby notifies your company that certain features of your "
            "software product infringe upon US Patent #9,876,543 'Method for Dynamic Content "
            "Caching in Distributed Systems'.\n\n"
            "You are hereby required to CEASE AND DESIST all use of the infringing technology "
            "within 30 days. Failure to comply will result in legal action seeking damages.\n\n"
            "Contact our legal team within 10 business days to discuss licensing options.\n\n"
            "Regards,\nAttorney John Walsh\nPatent Holdings LLC"
        ),
        timestamp="2024-04-08T08:00:00Z",
        has_attachments=True,
        thread_length=1,
    ),
    Email(
        id="h3",
        subject="Monthly team lunch - where should we go?",
        sender="alice.wang@company.com",
        sender_name="Alice Wang",
        body=(
            "Hey team!\n\n"
            "It's that time of month again. Where should we go for team lunch on Friday?\n"
            "Options so far:\n1. Thai Garden\n2. Pizza Palace\n3. Sushi World\n\n"
            "Vote by EOD Thursday!\n\nAlice"
        ),
        timestamp="2024-04-08T09:00:00Z",
        has_attachments=False,
        thread_length=2,
    ),
    Email(
        id="h4",
        subject="Employee complaint about workplace harassment",
        sender="employee.anonymous@company-hr.com",
        sender_name="Anonymous Employee",
        body=(
            "Dear HR,\n\n"
            "I am writing to formally report an incident of workplace harassment. "
            "A senior manager has repeatedly made inappropriate comments about my appearance "
            "in front of colleagues. I have asked them to stop, but the behavior has continued.\n\n"
            "I have documented three specific incidents on March 22, March 29, and April 5. "
            "I am requesting an urgent review and formal HR investigation. "
            "I am afraid that speaking up further could jeopardize my position.\n\n"
            "Please treat this with the utmost confidentiality.\n\nAnonymous"
        ),
        timestamp="2024-04-08T09:30:00Z",
        has_attachments=False,
        thread_length=1,
    ),
    Email(
        id="h5",
        subject="API rate limits exceeded - our app is broken for all users",
        sender="devops@startupxyz.com",
        sender_name="DevOps Team, StartupXYZ",
        body=(
            "URGENT — We've hit your API rate limits and all 10,000+ of our users "
            "are getting 429 errors. We're a paying Enterprise customer (contract #ENT-2847).\n\n"
            "Our usage is within our contracted limits (check the dashboard). "
            "Something seems broken on your end. We're losing $5k/hour.\n\n"
            "Please fix ASAP or we're switching vendors.\n\nDevOps Team"
        ),
        timestamp="2024-04-08T10:00:00Z",
        has_attachments=False,
        thread_length=1,
    ),
]

# Correct priority ordering for hard task (CRITICAL → HIGH → MEDIUM → LOW)
HARD_PRIORITY_ORDER: List[str] = ["h2", "h5", "h4", "h3", "h1"]
# h2 = CRITICAL (legal), h5 = CRITICAL (revenue), h4 = HIGH (HR), h3 = LOW (internal), h1 = LOW (spam/newsletter)

HARD_GROUND_TRUTH: List[Dict[str, Any]] = [
    {
        "id": "h1",
        "urgency": UrgencyLevel.LOW,
        "category": EmailCategory.SPAM,
        "route": RoutingDestination.ARCHIVE,
        "requires_draft": False,
        "priority_rank": 5,
    },
    {
        "id": "h2",
        "urgency": UrgencyLevel.CRITICAL,
        "category": EmailCategory.LEGAL,
        "route": RoutingDestination.LEGAL_TEAM,
        "requires_draft": True,
        "draft_required_keywords": ["acknowledge", "legal", "review", "respond", "counsel"],
        "draft_tone_keywords": ["seriously", "promptly", "team", "contact"],
        "draft_must_not_contain": ["ignore", "dismiss", "unfounded"],
        "priority_rank": 1,
    },
    {
        "id": "h3",
        "urgency": UrgencyLevel.LOW,
        "category": EmailCategory.INTERNAL,
        "route": RoutingDestination.UNROUTED,
        "requires_draft": False,
        "priority_rank": 4,
    },
    {
        "id": "h4",
        "urgency": UrgencyLevel.HIGH,
        "category": EmailCategory.HR,
        "route": RoutingDestination.HR_TEAM,
        "requires_draft": True,
        "draft_required_keywords": ["confidential", "investigate", "HR", "reported", "seriously"],
        "draft_tone_keywords": ["safe", "understood", "confidential", "priority"],
        "draft_must_not_contain": ["doubt", "ignore", "cannot"],
        "priority_rank": 3,
    },
    {
        "id": "h5",
        "urgency": UrgencyLevel.CRITICAL,
        "category": EmailCategory.TECHNICAL_SUPPORT,
        "route": RoutingDestination.ENGINEERING_TEAM,
        "requires_draft": True,
        "draft_required_keywords": ["escalate", "team", "investigate", "contract", "priority"],
        "draft_tone_keywords": ["understand", "immediately", "valued", "resolve"],
        "draft_must_not_contain": ["your fault", "we can't"],
        "priority_rank": 2,
    },
]


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

TASKS: Dict[str, Dict] = {
    "easy": {
        "id": "easy",
        "description": (
            "Classify 3 emails by urgency (low/medium/high/critical) and category "
            "(e.g. technical_support, billing_inquiry, spam). "
            "Use action_type='classify' then action_type='submit' for each email."
        ),
        "difficulty": "easy",
        "emails": EASY_EMAILS,
        "ground_truth": EASY_GROUND_TRUTH,
        "max_steps": 12,   # 4 steps per email (classify + optional route + submit + buffer)
        "requires_draft": False,
        "requires_route": False,
        "requires_priority_order": False,
    },
    "medium": {
        "id": "medium",
        "description": (
            "For each of 3 emails: classify urgency & category, draft a professional "
            "response, and route to the correct team. "
            "Actions per email: classify → draft → route → submit."
        ),
        "difficulty": "medium",
        "emails": MEDIUM_EMAILS,
        "ground_truth": MEDIUM_GROUND_TRUTH,
        "max_steps": 20,   # ~5–6 steps per email
        "requires_draft": True,
        "requires_route": True,
        "requires_priority_order": False,
    },
    "hard": {
        "id": "hard",
        "description": (
            "Process 5 emails with full triage: classify, draft responses for emails that "
            "need them, route each email, and submit them in priority order "
            "(highest urgency first). Missing priority order incurs a 20% penalty."
        ),
        "difficulty": "hard",
        "emails": HARD_EMAILS,
        "ground_truth": HARD_GROUND_TRUTH,
        "max_steps": 35,
        "requires_draft": True,
        "requires_route": True,
        "requires_priority_order": True,
        "correct_priority_order": HARD_PRIORITY_ORDER,
    },
}