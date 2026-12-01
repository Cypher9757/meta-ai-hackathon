"""
Email Triage & Response Environment — Typed Models
===================================================
All Action, Observation, and State models for the environment.
Uses Pydantic v2 for strict runtime type validation.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class UrgencyLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EmailCategory(str, Enum):
    CUSTOMER_COMPLAINT = "customer_complaint"
    BILLING_INQUIRY = "billing_inquiry"
    TECHNICAL_SUPPORT = "technical_support"
    SALES_INQUIRY = "sales_inquiry"
    SPAM = "spam"
    INTERNAL = "internal"
    HR = "hr"
    LEGAL = "legal"
    OTHER = "other"


class RoutingDestination(str, Enum):
    SUPPORT_TEAM = "support_team"
    BILLING_TEAM = "billing_team"
    SALES_TEAM = "sales_team"
    ENGINEERING_TEAM = "engineering_team"
    LEGAL_TEAM = "legal_team"
    HR_TEAM = "hr_team"
    MANAGEMENT = "management"
    ARCHIVE = "archive"
    UNROUTED = "unrouted"


# ---------------------------------------------------------------------------
# Email data structures
# ---------------------------------------------------------------------------

class Email(BaseModel):
    """Represents an email in the inbox."""
    id: str
    subject: str
    sender: str
    sender_name: str
    body: str
    timestamp: str
    has_attachments: bool = False
    thread_length: int = 1


class TriageAction(BaseModel):
    """
    Action the agent takes each step.

    The agent can do one of the following on each step:
    - classify   : set urgency + category for the current email
    - draft      : write a response draft for the current email
    - route      : assign the email to a team / destination
    - submit     : mark the current email as fully processed (moves to next)
    - escalate   : flag email for human review (earns partial credit)

    Fields that are not relevant to the chosen action_type can be left None.
    """
    action_type: str = Field(
        ...,
        description="One of: classify, draft, route, submit, escalate",
    )

    # For action_type = "classify"
    urgency: Optional[UrgencyLevel] = Field(
        None,
        description="Urgency classification for the email.",
    )
    category: Optional[EmailCategory] = Field(
        None,
        description="Category classification for the email.",
    )

    # For action_type = "draft"
    response_draft: Optional[str] = Field(
        None,
        description="The full text of the drafted reply email.",
    )
    tone: Optional[str] = Field(
        None,
        description="Tone of the reply: professional, empathetic, brief, formal.",
    )

    # For action_type = "route"
    destination: Optional[RoutingDestination] = Field(
        None,
        description="The team or destination to route this email to.",
    )
    routing_note: Optional[str] = Field(
        None,
        description="Optional note explaining the routing decision.",
    )

    # For action_type = "escalate"
    escalation_reason: Optional[str] = Field(
        None,
        description="Reason for escalating to human review.",
    )

    # Universal fields
    reasoning: Optional[str] = Field(
        None,
        description="Agent's reasoning chain for this action (used for partial credit).",
    )


class TriageObservation(BaseModel):
    """What the agent observes after each action."""

    # Current email being processed
    current_email: Email
    email_index: int = Field(description="0-based index of the current email in the task inbox.")
    total_emails: int = Field(description="Total number of emails to process in this task.")

    # Task context
    task_id: str
    task_description: str
    difficulty: str

    # Episode tracking
    step_count: int
    max_steps: int
    done: bool

    # Reward signal
    reward: float = Field(description="Reward for the last action taken (0.0–1.0 partial).")
    cumulative_reward: float

    # Feedback
    feedback: str = Field(description="Detailed feedback on last action.")
    last_action_result: str = Field(description="Result of the last action: ok, error, warning.")
    last_action_error: Optional[str] = None

    # Current email processing state (what has been done to it so far)
    current_email_classified: bool = False
    current_email_drafted: bool = False
    current_email_routed: bool = False
    emails_completed: int = 0

    # Hint for struggling agents
    hint: Optional[str] = None


class TriageState(BaseModel):
    """Internal state of the environment (returned by /state)."""
    episode_id: str
    task_id: str
    step_count: int
    max_steps: int
    email_index: int
    total_emails: int
    emails_completed: int
    cumulative_reward: float
    done: bool
    current_email_classified: bool = False
    current_email_drafted: bool = False
    current_email_routed: bool = False
    # Per-email grading breakdown
    email_scores: List[Dict[str, Any]] = Field(default_factory=list)

