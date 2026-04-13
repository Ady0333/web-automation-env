from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ActionResult:
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class FormField:
    field_id: str
    label: str
    field_type: str  # text, email, password, tel, select, checkbox, textarea
    required: bool = True
    options: list[str] | None = None  # for select/checkbox
    validation_pattern: str | None = None
    depends_on: str | None = None  # field_id this depends on
    depends_value: str | None = None  # value that triggers visibility
    value: str = ""
    error: str = ""
    visible: bool = True


class Task(ABC):
    """Base class for all form-filling tasks."""

    task_id: str
    max_steps: int

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._fields: dict[str, FormField] = {}
        self._current_focus: str | None = None
        self._current_step: int = 0
        self._total_steps: int = 1
        self._submitted: bool = False
        self._step_count: int = 0
        self._cumulative_reward: float = 0.0
        self._rewarded_fields: set[str] = set()

    @abstractmethod
    def _build_fields(self) -> dict[str, FormField]:
        """Construct the form fields for this task."""

    @abstractmethod
    def _expected_values(self) -> dict[str, str]:
        """Return the target values the agent should fill in."""

    @abstractmethod
    def _validate_submission(self) -> tuple[bool, list[str]]:
        """Check if the form can be submitted. Returns (ok, errors)."""

    def initialize(self) -> dict[str, Any]:
        self._fields = self._build_fields()
        self._current_focus = None
        self._current_step = 0
        self._submitted = False
        self._step_count = 0
        self._cumulative_reward = 0.0
        self._rewarded_fields = set()
        return self.observation()

    def observation(self) -> dict[str, Any]:
        visible_fields = {
            fid: {
                "label": f.label,
                "type": f.field_type,
                "value": f.value,
                "error": f.error,
                "required": f.required,
                "options": f.options,
            }
            for fid, f in self._fields.items()
            if f.visible
        }
        return {
            "html": self._render_html(),
            "focus": self._current_focus,
            "filled_fields": {
                fid: f.value for fid, f in self._fields.items() if f.value
            },
            "errors": [
                f.error for f in self._fields.values() if f.error
            ],
            "step": self._current_step,
            "metadata": {
                "total_steps": self._total_steps,
                "submitted": self._submitted,
                "fields": visible_fields,
                "step_count": self._step_count,
            },
        }

    def validate_action(self, action: str, params: dict[str, Any]) -> str | None:
        """Return an error string if the action is invalid, else None."""
        if self._submitted:
            return "Form already submitted"

        if action == "click":
            fid = params.get("field_id", "")
            if fid not in self._fields:
                return f"Unknown field: {fid}"
            if not self._fields[fid].visible:
                return f"Field not visible: {fid}"

        elif action == "fill":
            fid = params.get("field_id", "")
            if fid not in self._fields:
                return f"Unknown field: {fid}"
            if not self._fields[fid].visible:
                return f"Field not visible: {fid}"
            if self._fields[fid].field_type in ("select", "checkbox"):
                return f"Cannot fill a {self._fields[fid].field_type} field, use the appropriate action"

        elif action == "select":
            fid = params.get("dropdown_id", "")
            if fid not in self._fields:
                return f"Unknown field: {fid}"
            ff = self._fields[fid]
            if ff.field_type != "select":
                return f"Field {fid} is not a dropdown"
            opt = params.get("option", "")
            if ff.options and opt not in ff.options:
                return f"Invalid option '{opt}' for {fid}"

        elif action == "checkbox":
            fid = params.get("checkbox_id", "")
            if fid not in self._fields:
                return f"Unknown field: {fid}"
            if self._fields[fid].field_type != "checkbox":
                return f"Field {fid} is not a checkbox"

        elif action in ("next_step", "previous_step", "submit", "verify_code"):
            pass  # validated in execute

        else:
            return f"Unknown action: {action}"

        return None

    def execute_action(self, action: str, params: dict[str, Any]) -> ActionResult:
        self._step_count += 1

        err = self.validate_action(action, params)
        if err:
            return ActionResult(reward=-0.05, done=False, info={"error": err})

        if action == "click":
            self._current_focus = params["field_id"]
            return ActionResult(reward=0.0, done=False)

        if action == "fill":
            return self._handle_fill(params["field_id"], params.get("text", ""))

        if action == "select":
            return self._handle_select(params["dropdown_id"], params.get("option", ""))

        if action == "checkbox":
            return self._handle_checkbox(
                params["checkbox_id"], params.get("value", "true")
            )

        if action == "next_step":
            return self._handle_next_step()

        if action == "previous_step":
            return self._handle_previous_step()

        if action == "verify_code":
            return self._handle_verify_code(params.get("code", ""))

        if action == "submit":
            return self._handle_submit()

        return ActionResult(reward=-0.05, done=False, info={"error": "Unhandled action"})

    def _handle_fill(self, field_id: str, text: str) -> ActionResult:
        self._fields[field_id].value = text
        self._fields[field_id].error = ""
        self._current_focus = field_id
        self._update_dependent_fields(field_id)
        return self._reward_for_field(field_id)

    def _handle_select(self, field_id: str, option: str) -> ActionResult:
        self._fields[field_id].value = option
        self._fields[field_id].error = ""
        self._update_dependent_fields(field_id)
        return self._reward_for_field(field_id)

    def _handle_checkbox(self, field_id: str, value: str) -> ActionResult:
        self._fields[field_id].value = value
        self._fields[field_id].error = ""
        return self._reward_for_field(field_id)

    def _handle_next_step(self) -> ActionResult:
        if self._current_step >= self._total_steps - 1:
            return ActionResult(
                reward=-0.05, done=False, info={"error": "Already on last step"}
            )
        self._current_step += 1
        return ActionResult(reward=0.0, done=False)

    def _handle_previous_step(self) -> ActionResult:
        if self._current_step <= 0:
            return ActionResult(
                reward=-0.05, done=False, info={"error": "Already on first step"}
            )
        self._current_step -= 1
        return ActionResult(reward=-0.05, done=False)

    def _handle_verify_code(self, code: str) -> ActionResult:
        return ActionResult(
            reward=-0.05, done=False,
            info={"error": "Verification not supported for this task"},
        )

    def _handle_submit(self) -> ActionResult:
        ok, errors = self._validate_submission()
        if not ok:
            for msg in errors:
                for f in self._fields.values():
                    if f.field_id in msg or f.label.lower() in msg.lower():
                        f.error = msg
                        break
            return ActionResult(
                reward=-0.1, done=False, info={"errors": errors}
            )
        self._submitted = True
        return self._submission_reward()

    @abstractmethod
    def _submission_reward(self) -> ActionResult:
        """Calculate the reward for a successful submission."""

    @abstractmethod
    def _reward_for_field(self, field_id: str) -> ActionResult:
        """Calculate incremental reward after filling a field."""

    def _update_dependent_fields(self, changed_field_id: str) -> None:
        """Show/hide fields based on dependency rules."""
        for f in self._fields.values():
            if f.depends_on == changed_field_id:
                trigger = self._fields[changed_field_id].value
                f.visible = trigger == f.depends_value

    def _render_html(self) -> str:
        lines = [f'<form id="task-{self.task_id}" step="{self._current_step}">']
        for f in self._fields.values():
            if not f.visible:
                continue
            cls = "error" if f.error else ""
            req = " required" if f.required else ""
            if f.field_type == "select":
                opts = "".join(
                    f'<option value="{o}"{"selected" if o == f.value else ""}>{o}</option>'
                    for o in (f.options or [])
                )
                lines.append(
                    f'  <label for="{f.field_id}">{f.label}</label>'
                    f'<select id="{f.field_id}" class="{cls}"{req}>{opts}</select>'
                )
            elif f.field_type == "checkbox":
                checked = " checked" if f.value == "true" else ""
                lines.append(
                    f'  <label><input type="checkbox" id="{f.field_id}"{checked}{req}/> {f.label}</label>'
                )
            elif f.field_type == "textarea":
                lines.append(
                    f'  <label for="{f.field_id}">{f.label}</label>'
                    f'<textarea id="{f.field_id}" class="{cls}"{req}>{f.value}</textarea>'
                )
            else:
                lines.append(
                    f'  <label for="{f.field_id}">{f.label}</label>'
                    f'<input type="{f.field_type}" id="{f.field_id}" '
                    f'value="{f.value}" class="{cls}"{req}/>'
                )
            if f.error:
                lines.append(f'  <span class="error-msg">{f.error}</span>')
        lines.append("</form>")
        return "\n".join(lines)

    @property
    def is_done(self) -> bool:
        return self._submitted or self._step_count >= self.max_steps

    @property
    def score(self) -> float:
        return min(max(self._cumulative_reward, 0.0), 1.0)
