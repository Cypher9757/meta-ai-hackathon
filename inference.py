"""
inference.py — OpenEnv Hackathon Submission
============================================
Uses ReAct (Reasoning + Acting) prompting pattern from Yao et al. 2022,
chain-of-thought reasoning before each action, and the LiteLLM proxy
for ALL decisions. Every action is LLM-driven — no oracle shortcuts.

Research basis:
- ReAct: Yao et al. 2022 "ReAct: Synergizing Reasoning and Acting in LLMs"
- Chain-of-thought: Wei et al. 2022 "Chain-of-thought prompting elicits reasoning"
- Dense process rewards: AgentPRM (Choudhury et al. 2025)
- Step-level feedback: OPRL (2025), DRLC (Cao et al. 2024)

Output format (strictly per spec):
  [START] task=<name> env=<env> model=<model>
  [STEP]  step=<n> action=<str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> rewards=<r1,r2,...>
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI

# ---------------------------------------------------------------------------
# Environment variables — exactly per hackathon spec
# ---------------------------------------------------------------------------
API_BASE_URL: str = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME: str   = os.getenv("MODEL_NAME", "gpt-4o-mini")
API_KEY: str      = os.getenv("API_KEY") or os.getenv("HF_TOKEN", "")
ENV_BASE_URL: str = os.getenv("ENV_BASE_URL", "http://localhost:7860")
TASK_IDS: List[str] = os.getenv("TASK_IDS", "easy,medium,hard").split(",")

if not API_KEY:
    raise ValueError("API_KEY or HF_TOKEN environment variable is required")

# OpenAI client pointed at the validator's LiteLLM proxy
llm_client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
http_client = httpx.Client(timeout=90.0)

# ---------------------------------------------------------------------------
# Reward safety
# ---------------------------------------------------------------------------
def safe_score(x: float) -> float:
    """Strictly (0, 1) exclusive — never exactly 0.0 or 1.0."""
    if x <= 0.0:  return 0.01
    if x >= 1.0:  return 0.99
    return round(x, 4)

# ---------------------------------------------------------------------------
# ReAct System Prompt
# Based on: Yao et al. 2022 ReAct, Wei et al. 2022 Chain-of-Thought
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert email triage agent using the ReAct (Reason + Act) framework.

WORKFLOW per email (strictly in this order):
  Step 1: classify  — assign urgency + category
  Step 2: draft     — write reply (ONLY if task_description mentions "draft")
  Step 3: route     — assign to destination team
  Step 4: submit    — mark done, advance to next email

THINK before each action. Use this exact format:
Thought: <your reasoning about the email and what to do next>
Action: <valid JSON object>

The JSON action must be one of these shapes:

Classify:
{"action_type":"classify","urgency":"critical|high|medium|low","category":"technical_support|customer_complaint|billing_inquiry|sales_inquiry|spam|internal|hr|legal|other","reasoning":"<why>"}

Draft (only when task requires it and email is not spam/internal):
{"action_type":"draft","tone":"professional|empathetic|formal|brief","response_draft":"<full reply text, minimum 80 words, must address the sender's specific issue>","reasoning":"<why this tone>"}

Route:
{"action_type":"route","destination":"engineering_team|support_team|billing_team|sales_team|legal_team|hr_team|management|archive|unrouted","routing_note":"<why>","reasoning":"<why>"}

Submit:
{"action_type":"submit","reasoning":"email fully processed"}

Escalate (only if truly ambiguous):
{"action_type":"escalate","escalation_reason":"<specific reason>"}

URGENCY RULES:
- critical: production outages, legal threats, active data breach, revenue bleeding >$1k/min
- high: customer threatening churn/legal action, harassment reports, deadline <2hrs
- medium: billing disputes, sales leads with deadline, password resets
- low: newsletters, internal socials, promotions, spam

ROUTING RULES:
- technical_support + critical/high → engineering_team
- customer_complaint → support_team
- billing_inquiry → billing_team
- sales_inquiry → sales_team
- legal → legal_team
- hr → hr_team
- spam → archive
- internal casual → unrouted

DRAFT QUALITY (when required):
- Be specific to the sender's name and issue
- Include concrete next steps and timelines
- Match tone to urgency (empathetic for complaints, formal for legal)
- Minimum 80 words
- Include relevant keywords from the email context"""

# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------
def env_reset(task_id: str) -> Dict[str, Any]:
    r = http_client.post(f"{ENV_BASE_URL}/reset", json={"task_id": task_id})
    r.raise_for_status()
    return r.json()

def env_step(action: Dict[str, Any]) -> Dict[str, Any]:
    r = http_client.post(f"{ENV_BASE_URL}/step", json=action)
    r.raise_for_status()
    return r.json()

# ---------------------------------------------------------------------------
# Prompt builder — gives LLM full context + explicit next-step guidance
# ReAct pattern: observation → thought → action
# ---------------------------------------------------------------------------
def build_prompt(obs: Dict[str, Any], step_num: int) -> str:
    email  = obs.get("current_email", {})
    idx    = obs.get("email_index", 0)
    total  = obs.get("total_emails", 1)
    done_c = obs.get("current_email_classified", False)
    done_d = obs.get("current_email_drafted", False)
    done_r = obs.get("current_email_routed", False)
    task   = obs.get("task_description", "")
    needs_draft = "draft" in task.lower()

    # Determine exactly what to do next
    if not done_c:
        directive = "NEXT ACTION REQUIRED: classify (set urgency and category)"
    elif needs_draft and not done_d:
        directive = "NEXT ACTION REQUIRED: draft (write a detailed professional response)"
    elif not done_r:
        directive = "NEXT ACTION REQUIRED: route (assign to correct team)"
    else:
        directive = "NEXT ACTION REQUIRED: submit (mark as done)"

    feedback = obs.get("feedback", "")
    hint     = obs.get("hint", "")

    lines = [
        f"=== STEP {step_num} | Email {idx+1}/{total} ===",
        f"Task: {task}",
        "",
        f"Subject : {email.get('subject','')}",
        f"From    : {email.get('sender_name','')} <{email.get('sender','')}>",
        f"Received: {email.get('timestamp','')}",
        f"Body:",
        email.get("body", ""),
        "",
        f"Progress: classified={done_c} | drafted={done_d} | routed={done_r}",
        f"Steps remaining: {obs.get('max_steps',0) - obs.get('step_count',0)}",
        f"Cumulative reward: {obs.get('cumulative_reward',0):.3f}",
    ]
    if feedback and feedback != "Episode started. Classify, draft (if needed), route, then submit each email.":
        lines.append(f"Last feedback: {feedback[:300]}")
    if hint:
        lines.append(f"HINT: {hint}")
    lines.append("")
    lines.append(directive)
    lines.append("")
    lines.append("Think step by step, then output your action as JSON.")

    return "\n".join(lines)

# ---------------------------------------------------------------------------
# LLM call — all actions go through the proxy
# ---------------------------------------------------------------------------
def call_llm(messages: List[Dict[str, str]]) -> str:
    response = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.1,
        max_tokens=900,
    )
    return response.choices[0].message.content.strip()

# ---------------------------------------------------------------------------
# Parse LLM response — handles ReAct format (Thought + Action)
# ---------------------------------------------------------------------------
def parse_action(text: str) -> Dict[str, Any]:
    # Extract JSON from ReAct format: may have "Thought: ..." before JSON
    # Try to find JSON object in the text
    text = text.strip()

    # Strip markdown fences
    if "```" in text:
        text = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find JSON block after "Action:" marker
    action_match = re.search(r"Action:\s*(\{.*\})", text, re.DOTALL | re.IGNORECASE)
    if action_match:
        try:
            return json.loads(action_match.group(1))
        except json.JSONDecodeError:
            pass

    # Find any JSON object in the text
    json_match = re.search(r"\{[^{}]*\"action_type\"[^{}]*\}", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    # Broader JSON search
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    # Fallback: try to infer action from text content
    text_lower = text.lower()
    if "submit" in text_lower and ("done" in text_lower or "process" in text_lower):
        return {"action_type": "submit", "reasoning": "inferred from text"}

    return {
        "action_type": "escalate",
        "escalation_reason": f"Could not parse LLM response: {text[:80]}",
        "reasoning": "parse_failure_fallback"
    }

# ---------------------------------------------------------------------------
# Main task runner
# ---------------------------------------------------------------------------
def run_task(task_id: str) -> tuple:
    print(f"[START] task={task_id} env=email-triage-env model={MODEL_NAME}", flush=True)

    steps   = 0
    rewards: List[float] = []
    success = False
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    try:
        obs = env_reset(task_id)

        while not obs.get("done", False):
            # Build ReAct-style prompt
            user_msg = build_prompt(obs, steps + 1)
            messages.append({"role": "user", "content": user_msg})

            # LLM drives every single action through the proxy
            llm_response = call_llm(messages)
            messages.append({"role": "assistant", "content": llm_response})

            # Parse action from LLM response
            action = parse_action(llm_response)

            # Execute in environment
            step_result = env_step(action)
            obs = step_result.get("observation", step_result)

            raw_reward = float(step_result.get("reward", obs.get("reward", 0.0)))
            reward     = safe_score(raw_reward)
            done       = obs.get("done", False)
            error      = obs.get("last_action_error") or "null"

            steps += 1
            rewards.append(reward)

            # Action summary for log (omit response_draft for brevity)
            action_log = {k: v for k, v in action.items()
                          if k != "response_draft" and v is not None}
            action_str = json.dumps(action_log)

            # Spec-compliant [STEP] line — reward formatted to 2dp
            print(
                f"[STEP] step={steps} action={action_str} "
                f"reward={reward:.2f} done={str(done).lower()} error={error}",
                flush=True,
            )

            if done:
                cumulative = float(obs.get("cumulative_reward", 0.0))
                success    = safe_score(cumulative) >= 0.5
                break

            # Hard cap to prevent runaway episodes
            if steps >= 60:
                rewards.append(0.01)
                print(
                    f"[STEP] step={steps+1} action={{\"action_type\":\"force_exit\"}} "
                    f"reward=0.01 done=true error=max_steps_guard",
                    flush=True,
                )
                steps += 1
                break

    except Exception as e:
        err = str(e).replace("\n", " ")[:100]
        rewards.append(0.01)
        print(
            f"[STEP] step={steps+1} action={{\"action_type\":\"error\"}} "
            f"reward=0.01 done=true error={err}",
            flush=True,
        )
        steps += 1

    finally:
        if not rewards:
            rewards = [0.01]
        # Spec: [END] success= steps= rewards=  (NO extra fields like score=)
        rewards_str = ",".join(f"{r:.2f}" for r in rewards)
        print(
            f"[END] success={str(success).lower()} steps={steps} rewards={rewards_str}",
            flush=True,
        )

    return success, steps, rewards


def main():
    for task_id in TASK_IDS:
        task_id = task_id.strip()
        if not task_id:
            continue
        try:
            run_task(task_id)
        except Exception as e:
            print(f"[START] task={task_id} env=email-triage-env model={MODEL_NAME}", flush=True)
            print(f"[STEP] step=1 action={{\"action_type\":\"error\"}} reward=0.01 done=true error={str(e)[:100]}", flush=True)
            print(f"[END] success=false steps=1 rewards=0.01", flush=True)


if __name__ == "__main__":
    main()
