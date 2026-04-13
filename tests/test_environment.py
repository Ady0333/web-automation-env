import pytest

from src.environment import WebAutomationEnv


class TestEnvironmentLifecycle:
    def test_reset_returns_observation(self):
        env = WebAutomationEnv("contact_form", seed=1)
        obs = env.reset()
        assert "html" in obs
        assert "focus" in obs
        assert "filled_fields" in obs
        assert obs["focus"] is None

    def test_step_before_reset_raises(self):
        env = WebAutomationEnv("contact_form")
        with pytest.raises(RuntimeError, match="not initialized"):
            env.step("click", field_id="name")

    def test_state_before_reset_raises(self):
        env = WebAutomationEnv("contact_form")
        with pytest.raises(RuntimeError, match="not initialized"):
            env.state()

    def test_close_then_step_raises(self):
        env = WebAutomationEnv("contact_form")
        env.reset()
        env.close()
        with pytest.raises(RuntimeError, match="closed"):
            env.step("click", field_id="name")

    def test_invalid_task_raises(self):
        with pytest.raises(ValueError, match="Unknown task"):
            WebAutomationEnv("nonexistent_task")

    def test_step_returns_required_keys(self):
        env = WebAutomationEnv("contact_form", seed=1)
        env.reset()
        result = env.step("click", field_id="name")
        assert "observation" in result
        assert "reward" in result
        assert "done" in result
        assert "info" in result

    def test_state_tracks_steps(self):
        env = WebAutomationEnv("contact_form", seed=1)
        env.reset()
        env.step("fill", field_id="name", text="Alice")
        st = env.state()
        assert st["step_count"] == 1
        assert len(st["history"]) == 1

    def test_double_reset(self):
        env = WebAutomationEnv("contact_form", seed=1)
        env.reset()
        env.step("fill", field_id="name", text="test")
        obs = env.reset()
        assert obs["filled_fields"] == {}

    def test_score_clamped(self):
        env = WebAutomationEnv("contact_form", seed=1)
        env.reset()
        assert 0.0 <= env.score <= 1.0
