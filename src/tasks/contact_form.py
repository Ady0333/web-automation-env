from __future__ import annotations

from typing import Any

from src.reward_calculator import field_match_reward
from src.tasks.base import ActionResult, FormField, Task

TARGET_NAME = "John Doe"
TARGET_EMAIL = "john.doe@example.com"
TARGET_MESSAGE = "I would like to learn more about your services."

PER_FIELD_REWARD = 0.2
SUBMIT_REWARD = 0.4


class ContactFormTask(Task):
    task_id = "contact_form"
    max_steps = 20

    def _build_fields(self) -> dict[str, FormField]:
        return {
            "name": FormField(
                field_id="name",
                label="Full Name",
                field_type="text",
                required=True,
            ),
            "email": FormField(
                field_id="email",
                label="Email Address",
                field_type="email",
                required=True,
            ),
            "message": FormField(
                field_id="message",
                label="Message",
                field_type="textarea",
                required=True,
            ),
        }

    def _expected_values(self) -> dict[str, str]:
        return {
            "name": TARGET_NAME,
            "email": TARGET_EMAIL,
            "message": TARGET_MESSAGE,
        }

    def _validate_submission(self) -> tuple[bool, list[str]]:
        errors: list[str] = []
        for fid, f in self._fields.items():
            if f.required and not f.value.strip():
                errors.append(f"{f.label} is required")
        email_val = self._fields["email"].value
        if email_val and "@" not in email_val:
            errors.append("Please enter a valid email address")
        return len(errors) == 0, errors

    def _reward_for_field(self, field_id: str) -> ActionResult:
        if field_id in self._rewarded_fields:
            return ActionResult(reward=0.0, done=False)

        expected = self._expected_values()
        if field_id not in expected:
            return ActionResult(reward=0.0, done=False)

        r = field_match_reward(
            self._fields[field_id].value,
            expected[field_id],
            PER_FIELD_REWARD,
        )
        if r > 0:
            self._rewarded_fields.add(field_id)
            self._cumulative_reward += r
        return ActionResult(reward=r, done=False)

    def _submission_reward(self) -> ActionResult:
        expected = self._expected_values()
        correct = sum(
            1 for fid, exp in expected.items()
            if self._fields[fid].value.strip() == exp.strip()
        )
        ratio = correct / len(expected)
        r = round(SUBMIT_REWARD * ratio, 4)
        self._cumulative_reward += r
        return ActionResult(reward=r, done=True, info={"success": True})
