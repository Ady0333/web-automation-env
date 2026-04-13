from __future__ import annotations

import logging
from typing import Any

from src.state_manager import EnvironmentState
from src.tasks import TASK_REGISTRY
from src.tasks.base import Task

logger = logging.getLogger(__name__)

VALID_TASKS = list(TASK_REGISTRY.keys())


class WebAutomationEnv:
    """OpenEnv-compatible web form automation environment.

    Supports three tasks of increasing difficulty: contact_form,
    registration_form, and dynamic_form.
    """

    def __init__(self, task_id: str = "contact_form", seed: int | None = None) -> None:
        if task_id not in TASK_REGISTRY:
            raise ValueError(
                f"Unknown task '{task_id}'. Choose from: {VALID_TASKS}"
            )
        self._task_id = task_id
        self._seed = seed
        self._task: Task | None = None
        self._state: EnvironmentState | None = None
        self._closed = False

    def reset(self) -> dict[str, Any]:
        """Initialize (or re-initialize) the environment and return the first observation."""
        task_cls = TASK_REGISTRY[self._task_id]
        self._task = task_cls(seed=self._seed)
        obs = self._task.initialize()
        self._state = EnvironmentState(task_id=self._task_id, observation=obs)
        self._closed = False
        logger.info("Environment reset: task=%s", self._task_id)
        return obs

    def step(self, action: str, **params: Any) -> dict[str, Any]:
        """Execute an action and return (observation, reward, done, info)."""
        self._ensure_running()
        assert self._task is not None
        assert self._state is not None

        result = self._task.execute_action(action, params)
        obs = self._task.observation()

        done = result.done or self._task.is_done
        error = result.info.get("error")

        self._state.record_step(
            action=action,
            params=params,
            reward=result.reward,
            done=done,
            error=error,
        )
        self._state.observation = obs

        return {
            "observation": obs,
            "reward": round(result.reward, 4),
            "done": done,
            "info": result.info,
        }

    def state(self) -> dict[str, Any]:
        """Return the full environment state for inspection."""
        self._ensure_running()
        assert self._task is not None
        assert self._state is not None

        return {
            "task_id": self._task_id,
            "score": self._task.score,
            "done": self._state.done,
            "step_count": self._state.step_count,
            "observation": self._state.observation,
            "history": self._state.to_dict()["history"],
        }

    def close(self) -> None:
        """Clean up environment resources."""
        self._closed = True
        self._task = None
        self._state = None
        logger.info("Environment closed")

    def _ensure_running(self) -> None:
        if self._closed:
            raise RuntimeError("Environment is closed. Call reset() first.")
        if self._task is None or self._state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def score(self) -> float:
        if self._task is None:
            return 0.0
        return self._task.score
