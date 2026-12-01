# 📧 Email Triage & Response RL Environment

> **OpenEnv Hackathon Submission** — A real-world reinforcement learning environment that simulates corporate inbox triage. An AI agent learns to classify email urgency and category, draft professional responses, and route emails to the correct team — all with dense, step-level reward signals.

---

## Table of Contents

1. [Overview & Motivation](#overview--motivation)
2. [Environment Architecture](#environment-architecture)
3. [Action Space](#action-space)
4. [Observation Space](#observation-space)
5. [Reward Function](#reward-function)
6. [Tasks](#tasks)
7. [Baseline Performance](#baseline-performance)
8. [Setup & Usage](#setup--usage)
9. [API Reference](#api-reference)
10. [Project Structure](#project-structure)

---

## Overview & Motivation

Email overload is a universal productivity challenge. Professionals spend an average of 2.5 hours per day managing email, with much of that time spent on routine triage decisions: *Is this urgent? Who should handle it? What's the right reply?*

This environment models that exact workflow as an RL problem. The agent is presented with a corporate inbox and must:

- **Classify** each email by urgency (`low` / `medium` / `high` / `critical`) and category (e.g. `technical_support`, `billing_inquiry`, `spam`)
- **Draft** a professional response for emails that require one
- **Route** each email to the appropriate team
- **Submit** emails in the correct priority order (hardest difficulty)

Unlike toy environments, every task here reflects real-world complexity: ambiguous urgency signals, emails requiring empathetic tone vs. brief acknowledgements, and cross-functional routing decisions.

---

## Environment Architecture

```
┌─────────────────────────────────────────────────────┐
│                  FastAPI HTTP Server                 │
│                   (port 7860)                        │
├──────────┬──────────┬────────────┬───────────────────┤
│  /reset  │  /step   │   /state   │  /grader /baseline│
└──────────┴──────────┴────────────┴───────────────────┘
                │
     EmailTriageEnvironment (stateful)
                │
    ┌───────────┴────────────┐
    │   Tasks (easy/med/hard) │
    │   Grader (score fns)    │
    │   Ground Truth Labels   │
    └─────────────────────────┘
```

The server is **stateful** — one active episode per running instance. Each Hugging Face Space hosts one environment. The Python client (`client.py`) wraps the HTTP API in a clean sync/async interface.

---

## Action Space

The agent submits one JSON action per step. Only fields relevant to the chosen `action_type` need to be populated.

| Field | Type | Description |
|---|---|---|
| `action_type` | `string` | **Required.** One of: `classify`, `draft`, `route`, `submit`, `escalate` |
| `urgency` | `string` | For `classify`: `low`, `medium`, `high`, `critical` |
| `category` | `string` | For `classify`: see categories below |
| `response_draft` | `string` | For `draft`: full text of the reply email |
| `tone` | `string` | For `draft`: `professional`, `empathetic`, `brief`, `formal` |
| `destination` | `string` | For `route`: target team (see routing destinations below) |
| `routing_note` | `string` | For `route`: optional explanation |
| `escalation_reason` | `string` | For `escalate`: reason for human escalation |
| `reasoning` | `string` | Universal: agent's chain-of-thought (encouraged) |

**Email Categories:**
`customer_complaint` · `billing_inquiry` · `technical_support` · `sales_inquiry` · `spam` · `internal` · `hr` · `legal` · `other`

**Routing Destinations:**
`support_team` · `billing_team` · `sales_team` · `engineering_team` · `legal_team` · `hr_team` · `management` · `archive` · `unrouted`

**Episode flow per email:**
```
classify → draft (if required) → route → submit
```
The agent may perform these in any order before `submit`. Only the best score per action type per email is kept (retrying is allowed without penalty unless actions are identical).

---

## Observation Space

After every action, the environment returns a `TriageObservation` JSON object:

| Field | Type | Description |
|---|---|---|
| `current_email` | `Email` | Full email object (id, subject, sender, body, timestamp) |
| `email_index` | `int` | 0-based index of the current email |
| `total_emails` | `int` | Total emails in this task |
| `task_id` | `string` | Active task identifier |
| `task_description` | `string` | Human-readable task goal |
| `difficulty` | `string` | `easy`, `medium`, or `hard` |
| `step_count` | `int` | Steps taken this episode |
| `max_steps` | `int` | Step budget for this task |
| `done` | `bool` | Whether the episode has ended |
| `reward` | `float` | Reward for the last action (0.0–0.4) |
| `cumulative_reward` | `float` | Total reward accumulated so far |
| `feedback` | `string` | Detailed natural-language feedback on last action |
| `last_action_result` | `string` | `ok`, `error`, or `warning` |
| `last_action_error` | `string?` | Error code if applicable, else `null` |
| `current_email_classified` | `bool` | Whether classify was done for current email |
| `current_email_drafted` | `bool` | Whether draft was done for current email |
| `current_email_routed` | `bool` | Whether route was done for current email |
| `emails_completed` | `int` | Number of emails submitted so far |
| `hint` | `string?` | Hint if agent appears to be stuck |

---

## Reward Function

Rewards are **dense** — the agent receives feedback at every step, not just at episode end.

| Action | Reward | Notes |
|---|---|---|
| `classify` correct urgency | +0.10 | Exact match only |
| `classify` correct category | +0.10 | Exact match only |
| `draft` keyword coverage | up to +0.25 | Proportional to required keywords found |
| `draft` tone markers | up to +0.10 | Proportional to tone keywords found |
| `draft` no prohibited phrases | +0.05 | All-or-nothing bonus |
| `route` correct destination | +0.20 | Full credit |
| `route` adjacent destination | +0.07 | Partial credit for near-miss |
| `submit` progress | +0.05 | Small reward for advancing |
| `escalate` | +0.10 | Partial credit — better than skipping |
| Priority order bonus (hard) | up to +0.20 | Kendall tau distance scoring |
| Repeated identical action | −0.05 | Loop detection penalty |
| Exceeding `max_steps` | episode ends | Remaining emails score 0 |

**Final score** is normalized to [0.0, 1.0] across all emails in the task.

---

## Tasks

### Task 1: Easy — Classification Only

- **3 emails**, **12 max steps**
- Goal: Classify urgency and category for each email, then submit
- No drafting or routing required
- Emails: production outage, billing dispute, spam

| Email | Subject | Expected Urgency | Expected Category |
|---|---|---|---|
| e1 | URGENT: Production database is down! | `critical` | `technical_support` |
| e2 | Question about my invoice #INV-20242801 | `medium` | `billing_inquiry` |
| e3 | Congratulations! You've won a free iPhone! | `low` | `spam` |

---

### Task 2: Medium — Classify + Draft + Route

- **3 emails**, **20 max steps**
- Goal: Classify, write a professional response, and route each email
- Draft quality is scored on keyword coverage, tone, and prohibited phrases

| Email | Subject | Urgency | Category | Route |
|---|---|---|---|---|
| m1 | Disappointed - want refund | `high` | `customer_complaint` | `support_team` |
| m2 | Interested in Enterprise Plan pricing | `medium` | `sales_inquiry` | `sales_team` |
| m3 | Password reset not working | `high` | `technical_support` | `support_team` |

---

### Task 3: Hard — Full Triage with Priority Ordering

- **5 emails**, **35 max steps**
- Goal: Full triage (classify + draft where needed + route) AND submit emails in priority order (highest urgency first)
- Priority ordering scored via Kendall tau distance (partial credit for near-correct ordering)

| Email | Subject | Urgency | Category | Priority Rank |
|---|---|---|---|---|
| h2 | LEGAL NOTICE: Cease and Desist | `critical` | `legal` | 1st |
| h5 | API rate limits — app broken for all users | `critical` | `technical_support` | 2nd |
| h4 | Employee complaint about workplace harassment | `high` | `hr` | 3rd |
| h3 | Monthly team lunch — where should we go? | `low` | `internal` | 4th |
| h1 | Follow-up on last week's webinar | `low` | `spam` | 5th |

**Correct submission order:** `h2 → h5 → h4 → h3 → h1`

---

## Baseline Performance

Run the oracle baseline (which knows ground truth) via the `/baseline` endpoint:

```bash
curl http://localhost:7860/baseline
```

| Task | Oracle Score | Description |
|---|---|---|
| Easy | 1.00 | Perfect classify on all 3 emails |
| Medium | 1.00 | Perfect classify + draft + route |
| Hard | 1.00 | Perfect classify + draft + route + priority order |

A realistic LLM agent (GPT-4o-mini) achieves approximately:

| Task | Expected Score | Notes |
|---|---|---|
| Easy | ~0.85–0.95 | Occasional category confusion |
| Medium | ~0.60–0.80 | Draft keyword misses are common |
| Hard | ~0.45–0.70 | Priority ordering is the biggest challenge |

---

## Setup & Usage

### Option 1: Docker (Recommended)

```bash
# Build
docker build -t email-triage-env .

# Run
docker run -p 7860:7860 email-triage-env

# Health check
curl http://localhost:7860/health
```

### Option 2: Local Python

```bash
pip install -r requirements.txt

# From project root
PYTHONPATH=. uvicorn server.app:app --host 0.0.0.0 --port 7860
```

### Running the Baseline Inference Script

```bash
export HF_TOKEN=your_api_key
export API_BASE_URL=https://api.openai.com/v1     # or any OpenAI-compatible endpoint
export MODEL_NAME=gpt-4o-mini
export ENV_BASE_URL=http://localhost:7860
export TASK_IDS=easy,medium,hard

python inference.py
```

### Using the Python Client

```python
from client import EmailTriageEnv
from models import TriageAction

# Sync usage
with EmailTriageEnv(base_url="http://localhost:7860").sync() as env:
    obs = env.reset(task_id="easy")
    print(obs.current_email.subject)

    result = env.step(TriageAction(
        action_type="classify",
        urgency="critical",
        category="technical_support",
        reasoning="Production DB down = critical technical issue",
    ))
    print(f"Reward: {result.reward}")
    print(f"Feedback: {result.feedback}")
```

```python
# Async usage
import asyncio
from client import EmailTriageEnv
from models import TriageAction

async def main():
    async with EmailTriageEnv(base_url="http://localhost:7860") as env:
        obs = await env.reset(task_id="medium")
        result = await env.step(TriageAction(
            action_type="classify",
            urgency="high",
            category="customer_complaint",
        ))

asyncio.run(main())
```

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/reset` | POST | Start a new episode (`{"task_id": "easy"}`) |
| `/step` | POST | Submit an action, receive observation + reward |
| `/state` | GET | Get current episode state (non-consuming) |
| `/tasks` | GET | List all tasks with descriptions and action schema |
| `/grader` | POST | Score a completed episode offline |
| `/baseline` | GET | Run oracle agent on all tasks, return scores |
| `/docs` | GET | Swagger UI (auto-generated) |

---

## Project Structure

```
.
├── models.py            # Pydantic models: Email, TriageAction, TriageObservation, TriageState
├── client.py            # Python client (sync + async)
├── inference.py         # Baseline inference script (OpenAI-compatible)
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container definition (HF Spaces compatible)
├── openenv.yaml         # OpenEnv specification metadata
├── README.md            # This file
└── server/
    ├── __init__.py
    ├── app.py           # FastAPI application + endpoints
    ├── environment.py   # Core RL environment logic
    ├── grader.py        # Deterministic scoring functions
    └── tasks.py         # Task definitions, emails, ground truth
```

---

## Tags

`openenv` · `email` · `triage` · `nlp` · `real-world` · `customer-support` · `classification` · `text-generation` · `reinforcement-learning`