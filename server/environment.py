"""
environment.py — Core RL Environment Logic
Zero-tolerance for 0.0 and 1.0 in every returned value.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from models import Email, TriageAction, TriageObservation, TriageState
from server.grader import score_classification, score_draft, score_routing, strict_score
from server.tasks import TASKS

# Minimum safe score — never return exactly 0.0
_MIN = 0.01
_MAX = 0.99


class EmailTriageEnvironment:

    def __init__(self) -> None:
        self._state = TriageState(
            episode_id="none", task_id="easy", step_count=0, max_steps=12,
            email_index=0, total_emails=0, emails_completed=0,
            # Start above 0 — never expose exact 0.0 via /state
            cumulative_reward=_MIN,
            done=True,
        )
        self._task:           Optional[Dict[str, Any]] = None
        self._emails:         List[Email]              = []
        self._ground_truth:   List[Dict[str, Any]]     = []
        self._email_scores:   List[Dict[str, float]]   = []
        self._current_classified = False
        self._current_drafted    = False
        self._current_routed     = False
        self._last_action_repr:  Optional[str] = None
        self._repeated_count     = 0
        self._submitted_order:   List[str] = []

    # ------------------------------------------------------------------
    # OpenEnv interface
    # ------------------------------------------------------------------

    def reset(self, task_id: str = "easy") -> TriageObservation:
        if task_id not in TASKS:
            raise ValueError(f"Unknown task_id '{task_id}'. Valid: {list(TASKS.keys())}")

        self._task         = TASKS[task_id]
        self._emails       = list(self._task["emails"])
        self._ground_truth = list(self._task["ground_truth"])

        self._state = TriageState(
            episode_id=str(uuid.uuid4()),
            task_id=task_id,
            step_count=0,
            max_steps=self._task["max_steps"],
            email_index=0,
            total_emails=len(self._emails),
            emails_completed=0,
            # Start at _MIN so /state never exposes 0.0
            cumulative_reward=_MIN,
            done=False,
        )
        # Initialize sub-scores at _MIN so /state never exposes 0.0
        self._email_scores = [
            {
                "email_id":             e.id,
                "classification_score": _MIN,
                "draft_score":          _MIN,
                "routing_score":        _MIN,
            }
            for e in self._emails
        ]
        self._current_classified = False
        self._current_drafted    = False
        self._current_routed     = False
        self._last_action_repr   = None
        self._repeated_count     = 0
        self._submitted_order    = []

        return self._build_observation(
            reward=_MIN,
            feedback="Episode started. Classify, draft (if needed), route, then submit each email.",
            result="ok", error=None,
        )

    def step(self, action: TriageAction) -> TriageObservation:
        if self._state.done:
            return self._build_observation(
                reward=_MIN,
                feedback="Episode already done. Call reset() to start new episode.",
                result="error", error="episode_done",
            )

        self._state.step_count += 1

        repr_key = f"{action.action_type}:{action.urgency}:{action.category}:{action.destination}"
        if repr_key == self._last_action_repr:
            self._repeated_count += 1
        else:
            self._repeated_count = 0
        self._last_action_repr = repr_key
        loop_penalty = -0.05 if self._repeated_count >= 2 else 0.0

        valid = {"classify", "draft", "route", "submit", "escalate"}
        if action.action_type not in valid:
            return self._build_observation(
                reward=_MIN,
                feedback=f"Unknown action_type '{action.action_type}'. Valid: {sorted(valid)}",
                result="error", error=f"unknown_action:{action.action_type}",
            )

        dispatch = {
            "classify": self._handle_classify,
            "draft":    self._handle_draft,
            "route":    self._handle_route,
            "submit":   self._handle_submit,
            "escalate": self._handle_escalate,
        }
        return dispatch[action.action_type](action, loop_penalty)

    @property
    def state(self) -> TriageState:
        return self._state

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------

    def _handle_classify(self, action: TriageAction, loop_penalty: float) -> TriageObservation:
        raw_reward, feedback = score_classification(action, self._current_gt())

        idx  = self._state.email_index
        prev = self._email_scores[idx]["classification_score"]
        # Only update if genuinely better (raw comparison before clamping)
        if raw_reward > prev:
            # Store clamped value — never 0.0 in email_scores
            self._email_scores[idx]["classification_score"] = strict_score(raw_reward)
            self._current_classified = True

        # Net reward: apply penalty then clamp to safe range
        net = max(_MIN, raw_reward + loop_penalty)
        self._state.cumulative_reward = strict_score(
            self._state.cumulative_reward + net
        )

        hint = None
        if self._state.step_count > (self._task["max_steps"] // 2) and not self._current_classified:
            hint = "Hint: use action_type='classify' with urgency and category fields."

        return self._build_observation(reward=net, feedback=feedback, result="ok", error=None, hint=hint)

    def _handle_draft(self, action: TriageAction, loop_penalty: float) -> TriageObservation:
        raw_reward, feedback = score_draft(action, self._current_gt())

        idx  = self._state.email_index
        prev = self._email_scores[idx]["draft_score"]
        if raw_reward > prev:
            self._email_scores[idx]["draft_score"] = strict_score(raw_reward)
            self._current_drafted = True

        net = max(_MIN, raw_reward + loop_penalty)
        self._state.cumulative_reward = strict_score(
            self._state.cumulative_reward + net
        )
        return self._build_observation(reward=net, feedback=feedback, result="ok", error=None)

    def _handle_route(self, action: TriageAction, loop_penalty: float) -> TriageObservation:
        raw_reward, feedback = score_routing(action, self._current_gt())

        idx  = self._state.email_index
        prev = self._email_scores[idx]["routing_score"]
        if raw_reward > prev:
            self._email_scores[idx]["routing_score"] = strict_score(raw_reward)
            self._current_routed = True

        net = max(_MIN, raw_reward + loop_penalty)
        self._state.cumulative_reward = strict_score(
            self._state.cumulative_reward + net
        )
        return self._build_observation(reward=net, feedback=feedback, result="ok", error=None)

    def _handle_submit(self, action: TriageAction, *_) -> TriageObservation:
        email = self._emails[self._state.email_index]
        self._submitted_order.append(email.id)
        self._state.emails_completed += 1
        self._state.email_index      += 1
        done = self._state.email_index >= self._state.total_emails

        if done:
            self._state.done = True

            bonus = _MIN  # default safe value — never 0.0
            if self._task.get("requires_priority_order") and self._submitted_order:
                from server.grader import score_priority_order
                raw_bonus, _ = score_priority_order(
                    self._submitted_order,
                    self._task.get("correct_priority_order", [])
                )
                # raw_bonus can be 0.0 (worst order) — clamp immediately
                bonus = strict_score(raw_bonus)
                self._state.cumulative_reward = strict_score(
                    self._state.cumulative_reward + bonus
                )

            # Normalise cumulative to (0,1) exclusive
            n            = self._state.total_emails
            max_possible = n * 0.8 + (0.20 if self._task.get("requires_priority_order") else 0.0)
            raw_final    = self._state.cumulative_reward / max(max_possible, 0.001)
            final        = strict_score(raw_final)
            self._state.cumulative_reward = final

            feedback = (
                f"All {n} emails processed. Final score: {final:.3f}.\n"
                + "\n".join(
                    f"  {s['email_id']}: classify={s['classification_score']:.3f} "
                    f"draft={s['draft_score']:.3f} route={s['routing_score']:.3f}"
                    for s in self._email_scores
                )
            )
            return self._build_observation(
                reward=bonus, feedback=feedback, result="ok", error=None, done=True,
            )

        # Progress reward (potential-based shaping)
        self._current_classified = False
        self._current_drafted    = False
        self._current_routed     = False
        self._last_action_repr   = None
        self._repeated_count     = 0

        feedback = f"Email submitted. Moving to {self._state.email_index + 1}/{self._state.total_emails}."
        return self._build_observation(reward=0.05, feedback=feedback, result="ok", error=None)

    def _handle_escalate(self, action: TriageAction, *_) -> TriageObservation:
        self._state.cumulative_reward = strict_score(self._state.cumulative_reward + 0.10)
        self._submitted_order.append(self._emails[self._state.email_index].id)
        self._state.emails_completed += 1
        self._state.email_index      += 1
        done = self._state.email_index >= self._state.total_emails
        if done:
            self._state.done = True

        reason   = action.escalation_reason or "No reason given"
        feedback = f"Escalated (+0.10 partial). Reason: {reason}"
        return self._build_observation(reward=0.10, feedback=feedback, result="ok", error=None, done=done)

    # ------------------------------------------------------------------
    # Core helper — strict_score applied to EVERY numeric value
    # ------------------------------------------------------------------

    def _current_gt(self) -> Dict[str, Any]:
        return self._ground_truth[self._state.email_index]

    def _build_observation(
        self,
        reward: float,
        feedback: str,
        result: str,
        error: Optional[str],
        done: Optional[bool] = None,
        hint: Optional[str]  = None,
    ) -> TriageObservation:
        idx           = min(self._state.email_index, self._state.total_emails - 1)
        current_email = self._emails[idx] if self._emails else None

        if self._state.step_count >= self._state.max_steps and not self._state.done:
            self._state.done = True
            feedback += f" [Max steps {self._state.max_steps} reached]"

        effective_done = done if done is not None else self._state.done

        # strict_score is the SINGLE exit gate — every reward clamped here
        safe_reward      = strict_score(reward)
        safe_cumulative  = strict_score(self._state.cumulative_reward)

        return TriageObservation(
            current_email=current_email,
            email_index=self._state.email_index,
            total_emails=self._state.total_emails,
            task_id=self._state.task_id,
            task_description=self._task["description"] if self._task else "",
            difficulty=self._task["difficulty"] if self._task else "easy",
            step_count=self._state.step_count,
            max_steps=self._state.max_steps,
            done=effective_done,
            reward=round(safe_reward, 4),
            cumulative_reward=round(safe_cumulative, 4),
            feedback=feedback,
            last_action_result=result,
            last_action_error=error,
            current_email_classified=self._current_classified,
            current_email_drafted=self._current_drafted,
            current_email_routed=self._current_routed,
            emails_completed=self._state.emails_completed,
            hint=hint,
        )
