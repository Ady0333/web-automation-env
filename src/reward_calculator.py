from __future__ import annotations

from typing import Any


def field_match_reward(
    actual: str,
    expected: str,
    per_field_reward: float,
    *,
    partial: bool = True,
) -> float:
    """Score how well the actual value matches the expected value.

    With partial=True, a substring or case-insensitive match earns half credit.
    """
    if not actual or not expected:
        return 0.0
    if actual.strip() == expected.strip():
        return per_field_reward
    if partial and _fuzzy_match(actual, expected):
        return per_field_reward * 0.5
    return 0.0


def _fuzzy_match(actual: str, expected: str) -> bool:
    a = actual.strip().lower()
    e = expected.strip().lower()
    if a == e:
        return True
    # substring in either direction
    if a in e or e in a:
        return True
    return False


def submission_bonus(
    fields: dict[str, str],
    expected: dict[str, str],
    bonus: float,
) -> float:
    """Award the submission bonus scaled by how many fields are correct."""
    if not expected:
        return bonus
    correct = sum(
        1 for fid, exp in expected.items()
        if fields.get(fid, "").strip() == exp.strip()
    )
    ratio = correct / len(expected)
    return round(bonus * ratio, 4)


def clamp_score(reward: float) -> float:
    return min(max(reward, 0.0), 1.0)


def total_field_reward(
    filled: dict[str, str],
    expected: dict[str, str],
    per_field: float,
    already_rewarded: set[str],
) -> tuple[float, set[str]]:
    """Calculate reward for all newly-correct fields. Returns (reward, updated_rewarded_set)."""
    reward = 0.0
    newly_rewarded = set(already_rewarded)
    for fid, exp in expected.items():
        if fid in already_rewarded:
            continue
        val = filled.get(fid, "")
        r = field_match_reward(val, exp, per_field)
        if r > 0:
            reward += r
            newly_rewarded.add(fid)
    return round(reward, 4), newly_rewarded
