from __future__ import annotations

from typing import Any

from src.reward_calculator import field_match_reward
from src.tasks.base import ActionResult, FormField, Task
from src.web_simulator import generate_verification_code

PER_FIELD_REWARD = 0.1
VALIDATION_REWARD = 0.05
VERIFY_REWARD = 0.2
SUBMIT_REWARD = 0.4


class DynamicFormTask(Task):
    task_id = "dynamic_form"
    max_steps = 60

    def __init__(self, seed: int | None = None) -> None:
        super().__init__(seed)
        self._verification_code: str = ""
        self._code_verified: bool = False
        self._validated_fields: set[str] = set()

    def initialize(self) -> dict[str, Any]:
        self._verification_code = generate_verification_code(self._rng)
        self._code_verified = False
        self._validated_fields = set()
        obs = super().initialize()
        obs["metadata"]["verification_hint"] = (
            f"Verification code: {self._verification_code}"
        )
        return obs

    def _build_fields(self) -> dict[str, FormField]:
        return {
            "full_name": FormField(
                field_id="full_name",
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
            "account_type": FormField(
                field_id="account_type",
                label="Account Type",
                field_type="select",
                required=True,
                options=["personal", "business"],
            ),
            # conditional: only visible when account_type == "business"
            "company_name": FormField(
                field_id="company_name",
                label="Company Name",
                field_type="text",
                required=True,
                depends_on="account_type",
                depends_value="business",
                visible=False,
            ),
            "company_size": FormField(
                field_id="company_size",
                label="Company Size",
                field_type="select",
                required=True,
                options=["1-10", "11-50", "51-200", "201-1000", "1000+"],
                depends_on="account_type",
                depends_value="business",
                visible=False,
            ),
            "industry": FormField(
                field_id="industry",
                label="Industry",
                field_type="select",
                required=False,
                options=[
                    "Technology",
                    "Finance",
                    "Healthcare",
                    "Education",
                    "Retail",
                    "Manufacturing",
                    "Other",
                ],
            ),
            "newsletter": FormField(
                field_id="newsletter",
                label="Subscribe to newsletter",
                field_type="checkbox",
                required=False,
            ),
            "comments": FormField(
                field_id="comments",
                label="Additional Comments",
                field_type="textarea",
                required=False,
            ),
        }

    def _expected_values(self) -> dict[str, str]:
        base = {
            "full_name": "Jane Smith",
            "email": "jane.smith@example.com",
            "account_type": "business",
            "company_name": "Acme Corp",
            "company_size": "51-200",
            "industry": "Technology",
            "newsletter": "true",
            "comments": "Looking forward to using the platform.",
        }
        return base

    def _validate_submission(self) -> tuple[bool, list[str]]:
        errors: list[str] = []
        for fid, f in self._fields.items():
            if f.visible and f.required and not f.value.strip():
                errors.append(f"{f.label} is required")

        email = self._fields["email"].value
        if email and "@" not in email:
            errors.append("Please enter a valid email address")

        if not self._code_verified:
            errors.append("Verification code required before submission")

        return len(errors) == 0, errors

    def _handle_verify_code(self, code: str) -> ActionResult:
        if self._code_verified:
            return ActionResult(reward=0.0, done=False, info={"msg": "Already verified"})
        if code.strip() == self._verification_code:
            self._code_verified = True
            self._cumulative_reward += VERIFY_REWARD
            return ActionResult(reward=VERIFY_REWARD, done=False, info={"verified": True})
        return ActionResult(
            reward=-0.15, done=False,
            info={"error": "Incorrect verification code"},
        )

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

        # bonus for passing validation on key fields
        validation_bonus = 0.0
        if r > 0 and field_id not in self._validated_fields:
            if field_id in ("email", "full_name", "company_name"):
                self._validated_fields.add(field_id)
                validation_bonus = VALIDATION_REWARD

        total = r + validation_bonus
        if total > 0:
            self._rewarded_fields.add(field_id)
            self._cumulative_reward += total
        return ActionResult(reward=total, done=False)

    def _submission_reward(self) -> ActionResult:
        expected = self._expected_values()
        visible_expected = {
            fid: exp for fid, exp in expected.items()
            if self._fields[fid].visible
        }
        correct = sum(
            1 for fid, exp in visible_expected.items()
            if self._fields[fid].value.strip() == exp.strip()
        )
        ratio = correct / max(len(visible_expected), 1)
        r = round(SUBMIT_REWARD * ratio, 4)
        self._cumulative_reward += r
        return ActionResult(reward=r, done=True, info={"success": True})

    def observation(self) -> dict[str, Any]:
        obs = super().observation()
        obs["metadata"]["code_verified"] = self._code_verified
        if not self._code_verified:
            obs["metadata"]["verification_hint"] = (
                f"Verification code: {self._verification_code}"
            )
        return obs
