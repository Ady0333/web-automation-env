from __future__ import annotations

from typing import Any

from src.reward_calculator import field_match_reward
from src.tasks.base import ActionResult, FormField, Task
from src.web_simulator import check_password_strength

TARGET_VALUES = {
    "username": "johndoe42",
    "email": "john.doe@example.com",
    "password": "SecureP@ss1",
    "confirm_password": "SecureP@ss1",
    "first_name": "John",
    "last_name": "Doe",
    "phone": "+1-555-123-4567",
    "country": "United States",
    "terms": "true",
}

STEP_FIELDS: dict[int, list[str]] = {
    0: ["username", "email", "password", "confirm_password"],
    1: ["first_name", "last_name", "phone"],
    2: ["country", "terms"],
}

PER_FIELD_REWARD = 0.15
STEP_COMPLETE_REWARD = 0.1
SUBMIT_REWARD = 0.3


class RegistrationFormTask(Task):
    task_id = "registration_form"
    max_steps = 40

    def __init__(self, seed: int | None = None) -> None:
        super().__init__(seed)
        self._total_steps = 3
        self._completed_steps: set[int] = set()

    def initialize(self) -> dict[str, Any]:
        self._completed_steps = set()
        return super().initialize()

    def _build_fields(self) -> dict[str, FormField]:
        return {
            "username": FormField(
                field_id="username",
                label="Username",
                field_type="text",
                required=True,
                validation_pattern="username",
            ),
            "email": FormField(
                field_id="email",
                label="Email",
                field_type="email",
                required=True,
            ),
            "password": FormField(
                field_id="password",
                label="Password",
                field_type="password",
                required=True,
            ),
            "confirm_password": FormField(
                field_id="confirm_password",
                label="Confirm Password",
                field_type="password",
                required=True,
            ),
            "first_name": FormField(
                field_id="first_name",
                label="First Name",
                field_type="text",
                required=True,
            ),
            "last_name": FormField(
                field_id="last_name",
                label="Last Name",
                field_type="text",
                required=True,
            ),
            "phone": FormField(
                field_id="phone",
                label="Phone Number",
                field_type="tel",
                required=False,
            ),
            "country": FormField(
                field_id="country",
                label="Country",
                field_type="select",
                required=True,
                options=[
                    "United States",
                    "Canada",
                    "United Kingdom",
                    "Germany",
                    "France",
                    "Japan",
                    "Australia",
                    "India",
                    "Brazil",
                    "Other",
                ],
            ),
            "terms": FormField(
                field_id="terms",
                label="I agree to the Terms of Service",
                field_type="checkbox",
                required=True,
            ),
        }

    def _expected_values(self) -> dict[str, str]:
        return dict(TARGET_VALUES)

    def _validate_step(self, step: int) -> list[str]:
        errors: list[str] = []
        field_ids = STEP_FIELDS.get(step, [])
        for fid in field_ids:
            f = self._fields[fid]
            if f.required and not f.value.strip():
                errors.append(f"{f.label} is required")

        if step == 0:
            pw = self._fields["password"].value
            cpw = self._fields["confirm_password"].value
            if pw:
                ok, msg = check_password_strength(pw)
                if not ok:
                    errors.append(msg)
            if pw and cpw and pw != cpw:
                errors.append("Passwords do not match")

        return errors

    def _validate_submission(self) -> tuple[bool, list[str]]:
        all_errors: list[str] = []
        for step in range(self._total_steps):
            all_errors.extend(self._validate_step(step))
        return len(all_errors) == 0, all_errors

    def _handle_next_step(self) -> ActionResult:
        errors = self._validate_step(self._current_step)
        if errors:
            for msg in errors:
                for fid in STEP_FIELDS.get(self._current_step, []):
                    if self._fields[fid].label.lower() in msg.lower() or fid in msg.lower():
                        self._fields[fid].error = msg
                        break
            return ActionResult(reward=-0.1, done=False, info={"errors": errors})

        step_reward = 0.0
        if self._current_step not in self._completed_steps:
            self._completed_steps.add(self._current_step)
            step_reward = STEP_COMPLETE_REWARD
            self._cumulative_reward += step_reward

        if self._current_step < self._total_steps - 1:
            self._current_step += 1
        return ActionResult(reward=step_reward, done=False)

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
        # mark final step complete
        if (self._total_steps - 1) not in self._completed_steps:
            self._completed_steps.add(self._total_steps - 1)
            self._cumulative_reward += STEP_COMPLETE_REWARD

        expected = self._expected_values()
        correct = sum(
            1 for fid, exp in expected.items()
            if self._fields[fid].value.strip() == exp.strip()
        )
        ratio = correct / len(expected)
        r = round(SUBMIT_REWARD * ratio, 4)
        self._cumulative_reward += r
        return ActionResult(reward=r, done=True, info={"success": True})
