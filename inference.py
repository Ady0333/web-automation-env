"""Baseline inference agent for the Web Automation Environment.

Runs a rule-based agent against each task and prints step-by-step results
in the required OpenEnv format.
"""
from __future__ import annotations

import sys
from typing import Any

from src.environment import WebAutomationEnv

MODEL_NAME = "rule-based-baseline"

CONTACT_FORM_ACTIONS: list[tuple[str, dict[str, Any]]] = [
    ("click", {"field_id": "name"}),
    ("fill", {"field_id": "name", "text": "John Doe"}),
    ("click", {"field_id": "email"}),
    ("fill", {"field_id": "email", "text": "john.doe@example.com"}),
    ("click", {"field_id": "message"}),
    ("fill", {"field_id": "message", "text": "I would like to learn more about your services."}),
    ("submit", {}),
]

REGISTRATION_FORM_ACTIONS: list[tuple[str, dict[str, Any]]] = [
    ("fill", {"field_id": "username", "text": "johndoe42"}),
    ("fill", {"field_id": "email", "text": "john.doe@example.com"}),
    ("fill", {"field_id": "password", "text": "SecureP@ss1"}),
    ("fill", {"field_id": "confirm_password", "text": "SecureP@ss1"}),
    ("next_step", {}),
    ("fill", {"field_id": "first_name", "text": "John"}),
    ("fill", {"field_id": "last_name", "text": "Doe"}),
    ("fill", {"field_id": "phone", "text": "+1-555-123-4567"}),
    ("next_step", {}),
    ("select", {"dropdown_id": "country", "option": "United States"}),
    ("checkbox", {"checkbox_id": "terms", "value": "true"}),
    ("submit", {}),
]


def build_dynamic_form_actions(obs: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Build the action sequence for the dynamic form task.

    The verification code is extracted from the observation metadata.
    """
    code = obs.get("metadata", {}).get("verification_hint", "")
    code = code.replace("Verification code: ", "").strip()

    return [
        ("fill", {"field_id": "full_name", "text": "Jane Smith"}),
        ("fill", {"field_id": "email", "text": "jane.smith@example.com"}),
        ("select", {"dropdown_id": "account_type", "option": "business"}),
        ("fill", {"field_id": "company_name", "text": "Acme Corp"}),
        ("select", {"dropdown_id": "company_size", "option": "51-200"}),
        ("select", {"dropdown_id": "industry", "option": "Technology"}),
        ("checkbox", {"checkbox_id": "newsletter", "value": "true"}),
        ("fill", {"field_id": "comments", "text": "Looking forward to using the platform."}),
        ("verify_code", {"code": code}),
        ("submit", {}),
    ]


TASK_ACTIONS: dict[str, list[tuple[str, dict[str, Any]]] | None] = {
    "contact_form": CONTACT_FORM_ACTIONS,
    "registration_form": REGISTRATION_FORM_ACTIONS,
    "dynamic_form": None,  # built dynamically
}


def run_task(task_id: str) -> None:
    env = WebAutomationEnv(task_id=task_id, seed=42)
    obs = env.reset()

    if task_id == "dynamic_form":
        actions = build_dynamic_form_actions(obs)
    else:
        actions = TASK_ACTIONS[task_id] or []

    print(f"[START] task={task_id} env=web_automation_env model={MODEL_NAME}")

    rewards: list[str] = []
    step_num = 0
    success = False

    for action_name, params in actions:
        step_num += 1
        result = env.step(action_name, **params)
        reward = result["reward"]
        done = result["done"]
        error = result["info"].get("error")

        rewards.append(f"{reward:.2f}")
        action_str = f"{action_name}({params})" if params else action_name
        error_str = "null" if error is None else error

        print(
            f"[STEP] step={step_num} action={action_str} "
            f"reward={reward:.2f} done={done} error={error_str}"
        )

        if done:
            success = result["info"].get("success", False)
            break

    final_score = env.score
    rewards_str = ",".join(rewards)
    print(
        f"[END] success={str(success).lower()} steps={step_num} "
        f"score={final_score:.2f} rewards={rewards_str}"
    )

    env.close()


def main() -> None:
    tasks = sys.argv[1:] if len(sys.argv) > 1 else list(TASK_ACTIONS.keys())
    for task_id in tasks:
        run_task(task_id)
        if task_id != tasks[-1]:
            print()


if __name__ == "__main__":
    main()
