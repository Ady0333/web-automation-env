# Web Automation Environment

An OpenEnv-compatible environment that tests an agent's ability to fill out, validate, and submit HTML forms of increasing complexity.

## Tasks

| Task | Difficulty | Description |
|------|-----------|-------------|
| `contact_form` | Easy | Fill a 3-field contact form (name, email, message) and submit |
| `registration_form` | Medium | Complete a multi-step registration with password validation and terms acceptance |
| `dynamic_form` | Hard | Navigate conditional fields, business account logic, and a verification code challenge |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Python API

```python
from src.environment import WebAutomationEnv

env = WebAutomationEnv("contact_form", seed=42)
obs = env.reset()

result = env.step("fill", field_id="name", text="John Doe")
result = env.step("fill", field_id="email", text="john@example.com")
result = env.step("fill", field_id="message", text="Hello!")
result = env.step("submit")

print(env.score)  # 0.0 - 1.0
env.close()
```

### Running the Baseline Agent

```bash
# Run all tasks
python inference.py

# Run a specific task
python inference.py contact_form
```

### Docker

```bash
docker compose up --build
```

## Observation Space

Each `step()` returns an observation dict:

- `html` — Current form HTML with field states
- `focus` — ID of the focused field (or null)
- `filled_fields` — Map of field_id → value for populated fields
- `errors` — List of active validation error messages
- `step` — Current form step (multi-step forms)
- `metadata` — Task-specific info (progress, verification state, field schemas)

## Action Space

| Action | Parameters | Description |
|--------|-----------|-------------|
| `click` | `field_id` | Focus a form field |
| `fill` | `field_id`, `text` | Type text into a field |
| `select` | `dropdown_id`, `option` | Choose from a dropdown |
| `checkbox` | `checkbox_id`, `value` | Toggle a checkbox |
| `next_step` | — | Advance to next form step |
| `previous_step` | — | Go back a form step |
| `verify_code` | `code` | Submit a verification code |
| `submit` | — | Submit the form |

## Reward Structure

All tasks normalize scores to `[0.0, 1.0]`:

- **Per-field rewards** for correctly filling each field
- **Submission bonus** scaled by overall accuracy
- **Penalties** for invalid actions and validation failures
- **Partial credit** for partially correct values

## Tests

```bash
pytest tests/ -v
```

## License

MIT
