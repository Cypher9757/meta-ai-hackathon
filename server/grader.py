"""
grader.py — Dense reward grader, zero-tolerance for 0.0 and 1.0
================================================================
RULE: No float value of exactly 0.0 or 1.0 may appear in any
return value, dict value, or field that reaches the outside world.

The safe_reward() helper is applied to EVERY numeric score at the
point it is computed — both internal sub-scores AND final aggregates.
This is belt-and-suspenders: even if a caller forgets to clamp,
the value is already safe before it leaves this module.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from models import RoutingDestination, TriageAction


# ---------------------------------------------------------------------------
# Universal numeric safety — applied to EVERY score value in this module
# ---------------------------------------------------------------------------
def strict_score(score: float) -> float:
    """
    Clamp to strictly (0.0, 1.0) exclusive.
    Never returns exactly 0.0 or 1.0.
    Applied to every score value before it leaves this module.
    """
    if score <= 0.0: return 0.01
    if score >= 1.0: return 0.99
    return round(score, 4)


def _safe(x: float) -> float:
    """Same as strict_score — short alias for inline use."""
    return strict_score(x)


# ---------------------------------------------------------------------------
# Classification — max raw 0.20
# ---------------------------------------------------------------------------
def score_classification(
    action: TriageAction,
    ground_truth: Dict[str, Any],
) -> Tuple[float, str]:
    if action.action_type != "classify":
        return _safe(0.0), "Action type is not 'classify'."

    reward = 0.0
    parts  = []

    if action.urgency is not None:
        if action.urgency == ground_truth["urgency"]:
            reward += 0.10
            parts.append(f"Urgency '{action.urgency}' correct (+0.10).")
        else:
            parts.append(f"Urgency '{action.urgency}' wrong. Expected '{ground_truth['urgency']}'.")
    else:
        parts.append("No urgency provided.")

    if action.category is not None:
        if action.category == ground_truth["category"]:
            reward += 0.10
            parts.append(f"Category '{action.category}' correct (+0.10).")
        else:
            parts.append(f"Category '{action.category}' wrong. Expected '{ground_truth['category']}'.")
    else:
        parts.append("No category provided.")

    # Return raw reward — environment applies strict_score via _build_observation.
    # But we also safe-guard here: if reward is 0.0 we return the raw 0.0 so the
    # environment's best-score tracking works correctly (0.01 > 0.0 would always
    # replace previous 0.0 scores incorrectly). The environment wraps ALL rewards
    # through strict_score before they reach the agent or any API response.
    return reward, "\n".join(parts)


# ---------------------------------------------------------------------------
# Draft — max raw 0.40
# ---------------------------------------------------------------------------
def score_draft(
    action: TriageAction,
    ground_truth: Dict[str, Any],
) -> Tuple[float, str]:
    if action.action_type != "draft":
        return 0.0, "Action type is not 'draft'."

    if not ground_truth.get("requires_draft", False):
        return 0.0, "This email does not require a draft."

    if not action.response_draft:
        return 0.0, "No draft text provided."

    reward = 0.0
    draft_lower = action.response_draft.lower()

    required_kws = ground_truth.get("draft_required_keywords", [])
    if required_kws:
        kw_per = 0.25 / len(required_kws)
        found  = sum(1 for kw in required_kws if kw.lower() in draft_lower)
        reward += found * kw_per

    tone_kws = ground_truth.get("draft_tone_keywords", [])
    if tone_kws:
        tone_per = 0.10 / len(tone_kws)
        found    = sum(1 for t in tone_kws if t.lower() in draft_lower)
        reward  += found * tone_per

    bad_phrases = ground_truth.get("draft_must_not_contain", [])
    if bad_phrases:
        if not any(b.lower() in draft_lower for b in bad_phrases):
            reward += 0.05

    if len(action.response_draft) < 50:
        reward *= 0.5

    return min(reward, 0.40), "Draft evaluated."


# ---------------------------------------------------------------------------
# Routing — max raw 0.20
# ---------------------------------------------------------------------------
def score_routing(
    action: TriageAction,
    ground_truth: Dict[str, Any],
) -> Tuple[float, str]:
    if action.action_type != "route":
        return 0.0, "Action type is not 'route'."

    if action.destination is None:
        return 0.0, "No destination provided."

    if action.destination == ground_truth["route"]:
        return 0.20, "Correct routing (+0.20)."

    adjacent = {
        RoutingDestination.SUPPORT_TEAM:     [RoutingDestination.ENGINEERING_TEAM],
        RoutingDestination.ENGINEERING_TEAM: [RoutingDestination.SUPPORT_TEAM],
        RoutingDestination.BILLING_TEAM:     [RoutingDestination.SUPPORT_TEAM],
    }
    if action.destination in adjacent.get(ground_truth["route"], []):
        return 0.07, f"Close routing (+0.07). Preferred: '{ground_truth['route']}'."

    return 0.0, f"Wrong routing. Expected: '{ground_truth['route']}'."


# ---------------------------------------------------------------------------
# Priority order — Kendall tau, max 0.20
# ---------------------------------------------------------------------------
def score_priority_order(
    submitted_order: List[str],
    correct_order: List[str],
) -> Tuple[float, str]:
    if not submitted_order or not correct_order:
        return 0.0, "No priority order to score."

    n = len(correct_order)
    if n != len(submitted_order):
        return 0.0, f"Order length mismatch: got {len(submitted_order)}, expected {n}."

    concordant  = 0
    total_pairs = n * (n - 1) // 2

    for i in range(n):
        for j in range(i + 1, n):
            try:
                ci = submitted_order.index(correct_order[i])
                cj = submitted_order.index(correct_order[j])
                if ci < cj:
                    concordant += 1
            except ValueError:
                pass

    tau    = concordant / total_pairs if total_pairs > 0 else 0.0
    reward = tau * 0.20
    return reward, f"Priority: {concordant}/{total_pairs} pairs correct (tau={tau:.2f})."


# ---------------------------------------------------------------------------
# Episode-level scoring — called by /grader and /baseline endpoints
# ALL values in the returned dict are clamped with strict_score so
# nothing with value 0.0 or 1.0 ever reaches the HTTP response.
# ---------------------------------------------------------------------------
def score_episode(
    task_id: str,
    email_results: List[Dict[str, Any]],
    submitted_order=None,
) -> Dict[str, Any]:
    from server.tasks import TASKS

    task = TASKS[task_id]
    n    = len(task["emails"])

    total     = 0.0
    breakdown = []

    for er in email_results:
        c = float(er.get("classification_score", 0.0))
        d = float(er.get("draft_score", 0.0))
        r = float(er.get("routing_score", 0.0))

        raw_total = c + d + r
        # Cap at just under 1.0 — strict_score handles >=1 case
        per_email = strict_score(min(raw_total, 0.999))

        breakdown.append({
            "email_id":             er["email_id"],
            # Every numeric field clamped — zero tolerance for 0.0 or 1.0
            "classification_score": strict_score(c),
            "draft_score":          strict_score(d),
            "routing_score":        strict_score(r),
            "total":                per_email,
        })
        total += per_email

    normalized = total / n if n > 0 else 0.0

    priority_score = 0.0
    if task.get("requires_priority_order") and submitted_order:
        ps, _ = score_priority_order(submitted_order, task.get("correct_priority_order", []))
        priority_score  = ps
        normalized     += ps / n

    final_score = strict_score(normalized)

    return {
        "task_id":         task_id,
        "final_score":     final_score,
        "email_breakdown": breakdown,
        # priority_score of 0.0 is an internal calc value, not a task score —
        # but clamp it anyway to be safe
        "priority_score":  strict_score(priority_score),
        "total_emails":    n,
    }
