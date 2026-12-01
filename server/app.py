"""
app.py — FastAPI server exposing the OpenEnv HTTP API
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from models import TriageAction, TriageObservation, TriageState
from server.environment import EmailTriageEnvironment
from server.tasks import TASKS

app = FastAPI(
    title="Email Triage RL Environment",
    description=(
        "OpenEnv-compatible RL environment for email inbox triage. "
        "An AI agent classifies urgency/category, drafts responses, and routes emails. "
        "Dense process rewards at every step. Three difficulty tasks: easy/medium/hard."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

env = EmailTriageEnvironment()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
class ResetRequest(BaseModel):
    task_id: str = "easy"
    seed: Optional[int] = None

class StepResponse(BaseModel):
    observation: TriageObservation
    reward: float
    done: bool
    info: Dict[str, Any] = {}

class GraderRequest(BaseModel):
    task_id: str
    email_results: List[Dict[str, Any]]
    submitted_order: Optional[List[str]] = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "environment": "email-triage-env",
        "version":     "1.0.0",
        "docs":        "/docs",
        "health":      "/health",
        "tasks":       "/tasks",
    }

@app.get("/health")
def health():
    return {"status": "ok", "environment": "email-triage-env", "version": "1.0.0"}


@app.post("/reset", response_model=TriageObservation)
def reset_episode(request: Optional[ResetRequest] = None):
    """Start a new episode. Pass task_id: easy | medium | hard."""
    task_id = (request.task_id if request else None) or "easy"
    if task_id not in TASKS:
        raise HTTPException(400, f"Unknown task_id '{task_id}'. Valid: {list(TASKS.keys())}")
    return env.reset(task_id=task_id)


@app.post("/step", response_model=StepResponse)
def step(action: TriageAction):
    """Submit one action, receive observation + reward + done flag."""
    obs = env.step(action)
    return StepResponse(
        observation=obs,
        reward=obs.reward,
        done=obs.done,
        info={
            "step_count":        obs.step_count,
            "emails_completed":  obs.emails_completed,
            "cumulative_reward": obs.cumulative_reward,
            "last_action_error": obs.last_action_error,
        },
    )


@app.get("/state", response_model=TriageState)
def get_state():
    """Return current episode metadata without consuming a step."""
    return env.state


@app.get("/tasks")
def list_tasks():
    """List all tasks with descriptions, difficulty, and action schema."""
    info = {}
    for tid, task in TASKS.items():
        info[tid] = {
            "id":                      task["id"],
            "description":             task["description"],
            "difficulty":              task["difficulty"],
            "total_emails":            len(task["emails"]),
            "max_steps":               task["max_steps"],
            "requires_draft":          task["requires_draft"],
            "requires_route":          task["requires_route"],
            "requires_priority_order": task.get("requires_priority_order", False),
        }
    return {"tasks": info, "action_schema": TriageAction.model_json_schema()}


@app.post("/grader")
def grade_episode(request: GraderRequest):
    """Score a complete episode offline. Used by evaluation pipelines."""
    if request.task_id not in TASKS:
        raise HTTPException(400, f"Unknown task_id '{request.task_id}'. Valid: {list(TASKS.keys())}")
    from server.grader import score_episode
    return score_episode(
        task_id=request.task_id,
        email_results=request.email_results,
        submitted_order=request.submitted_order,
    )


@app.get("/baseline")
def run_baseline():
    """
    Oracle baseline: perfect classify + draft + route for all tasks.
    Used to verify the environment's upper bound and validate grader math.
    All scores should be in (0, 1) exclusive.
    """
    from server.grader import score_episode

    results = {}
    for task_id in ["easy", "medium", "hard"]:
        task    = TASKS[task_id]
        gt_list = task["ground_truth"]

        email_results = [
            {
                "email_id":            gt["id"],
                "classification_score": 0.20,
                "draft_score":          0.40 if gt.get("requires_draft") else 0.0,
                "routing_score":        0.20,
            }
            for gt in gt_list
        ]

        submitted_order = (
            task.get("correct_priority_order")
            if task.get("requires_priority_order")
            else None
        )

        score = score_episode(task_id, email_results, submitted_order)
        results[task_id] = {
            "final_score":    score["final_score"],
            "email_breakdown": score["email_breakdown"],
        }

    avg = round(sum(r["final_score"] for r in results.values()) / len(results), 4)
    return {"agent": "Oracle", "results": results, "average_score": avg}


@app.get("/ui")
def serve_ui():
    """Serve the interactive web UI (index.html)."""
    import os
    ui_path = os.path.join(os.path.dirname(__file__), "..", "index (1).html")
    if os.path.exists(ui_path):
        return FileResponse(ui_path)
    return {"error": "UI not found"}


def main():
    import uvicorn
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()
