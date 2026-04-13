from __future__ import annotations

import re
from typing import Any

VALIDATION_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$"),
    "tel": re.compile(r"^\+?[\d\s\-()]{7,15}$"),
    "url": re.compile(r"^https?://[^\s]+$"),
    "password_strong": re.compile(
        r"^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&])[A-Za-z\d@$!%*?&]{8,}$"
    ),
    "zip_code": re.compile(r"^\d{5}(-\d{4})?$"),
    "username": re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{2,19}$"),
}


def validate_field(value: str, field_type: str, pattern: str | None = None) -> str | None:
    """Validate a field value. Returns error message or None if valid."""
    if pattern and pattern in VALIDATION_PATTERNS:
        if not VALIDATION_PATTERNS[pattern].match(value):
            return f"Invalid format for {field_type}"

    if field_type == "email":
        if not VALIDATION_PATTERNS["email"].match(value):
            return "Please enter a valid email address"

    if field_type == "tel":
        if not VALIDATION_PATTERNS["tel"].match(value):
            return "Please enter a valid phone number"

    return None


def validate_required_fields(
    fields: dict[str, Any], required_ids: list[str]
) -> list[str]:
    """Check that all required fields have values. Returns list of error messages."""
    errors = []
    for fid in required_ids:
        f = fields.get(fid)
        if f is None:
            errors.append(f"Missing field: {fid}")
        elif not f.value.strip():
            errors.append(f"{f.label} is required")
    return errors


def check_password_strength(password: str) -> tuple[bool, str]:
    """Check if a password meets strength requirements."""
    if len(password) < 8:
        return False, "Password must be at least 8 characters"
    if not re.search(r"[A-Z]", password):
        return False, "Password must contain an uppercase letter"
    if not re.search(r"[a-z]", password):
        return False, "Password must contain a lowercase letter"
    if not re.search(r"\d", password):
        return False, "Password must contain a digit"
    if not re.search(r"[@$!%*?&]", password):
        return False, "Password must contain a special character (@$!%*?&)"
    return True, ""


def generate_verification_code(rng: Any) -> str:
    """Generate a 6-digit verification code using the provided RNG."""
    return str(rng.randint(100000, 999999))
