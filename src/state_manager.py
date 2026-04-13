from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class StepRecord:
    action: str
    params: dict[str, Any]
    reward: float
    done: bool
    error: str | None = None


@dataclass
class EnvironmentState:
    task_id: str
    observation: dict[str, Any] = field(default_factory=dict)
    history: list[StepRecord] = field(default_factory=list)
    total_reward: float = 0.0
    done: bool = False
    step_count: int = 0

    def record_step(
        self,
        action: str,
        params: dict[str, Any],
        reward: float,
        done: bool,
        error: str | None = None,
    ) -> None:
        self.history.append(
            StepRecord(action=action, params=params, reward=reward, done=done, error=error)
        )
        self.total_reward += reward
        self.done = done
        self.step_count += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "step_count": self.step_count,
            "total_reward": round(self.total_reward, 4),
            "done": self.done,
            "history": [
                {
                    "action": h.action,
                    "params": h.params,
                    "reward": round(h.reward, 4),
                    "done": h.done,
                    "error": h.error,
                }
                for h in self.history
            ],
        }

    @property
    def last_reward(self) -> float:
        if not self.history:
            return 0.0
        return self.history[-1].reward

    @property
    def rewards_list(self) -> list[float]:
        return [round(h.reward, 4) for h in self.history]
