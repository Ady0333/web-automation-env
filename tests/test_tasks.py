import pytest

from src.environment import WebAutomationEnv


class TestContactForm:
    def setup_method(self):
        self.env = WebAutomationEnv("contact_form", seed=42)
        self.env.reset()

    def test_fill_correct_fields_earns_reward(self):
        r1 = self.env.step("fill", field_id="name", text="John Doe")
        assert r1["reward"] > 0

    def test_fill_wrong_value_no_reward(self):
        r = self.env.step("fill", field_id="name", text="xyz")
        assert r["reward"] == 0.0

    def test_submit_empty_fails(self):
        r = self.env.step("submit")
        assert r["done"] is False
        assert r["reward"] < 0

    def test_full_completion(self):
        self.env.step("fill", field_id="name", text="John Doe")
        self.env.step("fill", field_id="email", text="john.doe@example.com")
        self.env.step("fill", field_id="message", text="I would like to learn more about your services.")
        r = self.env.step("submit")
        assert r["done"] is True
        assert self.env.score > 0.9

    def test_invalid_field_penalized(self):
        r = self.env.step("fill", field_id="nonexistent", text="x")
        assert r["reward"] < 0


class TestRegistrationForm:
    def setup_method(self):
        self.env = WebAutomationEnv("registration_form", seed=42)
        self.env.reset()

    def test_step_validation_blocks_advance(self):
        r = self.env.step("next_step")
        assert r["reward"] < 0
        assert r["done"] is False

    def test_password_mismatch_blocks(self):
        self.env.step("fill", field_id="username", text="johndoe42")
        self.env.step("fill", field_id="email", text="john.doe@example.com")
        self.env.step("fill", field_id="password", text="SecureP@ss1")
        self.env.step("fill", field_id="confirm_password", text="WrongPass1!")
        r = self.env.step("next_step")
        assert r["reward"] < 0

    def test_full_registration(self):
        self.env.step("fill", field_id="username", text="johndoe42")
        self.env.step("fill", field_id="email", text="john.doe@example.com")
        self.env.step("fill", field_id="password", text="SecureP@ss1")
        self.env.step("fill", field_id="confirm_password", text="SecureP@ss1")
        self.env.step("next_step")
        self.env.step("fill", field_id="first_name", text="John")
        self.env.step("fill", field_id="last_name", text="Doe")
        self.env.step("fill", field_id="phone", text="+1-555-123-4567")
        self.env.step("next_step")
        self.env.step("select", dropdown_id="country", option="United States")
        self.env.step("checkbox", checkbox_id="terms", value="true")
        r = self.env.step("submit")
        assert r["done"] is True
        assert self.env.score > 0.9


class TestDynamicForm:
    def setup_method(self):
        self.env = WebAutomationEnv("dynamic_form", seed=42)
        self.obs = self.env.reset()

    def test_conditional_fields_hidden_initially(self):
        fields = self.obs["metadata"]["fields"]
        assert "company_name" not in fields
        assert "company_size" not in fields

    def test_selecting_business_reveals_fields(self):
        self.env.step("select", dropdown_id="account_type", option="business")
        st = self.env.state()
        fields = st["observation"]["metadata"]["fields"]
        assert "company_name" in fields
        assert "company_size" in fields

    def test_wrong_verification_code(self):
        r = self.env.step("verify_code", code="000000")
        assert r["reward"] < 0

    def test_correct_verification_code(self):
        code = self.obs["metadata"]["verification_hint"].replace(
            "Verification code: ", ""
        )
        r = self.env.step("verify_code", code=code)
        assert r["reward"] > 0

    def test_submit_without_verification_fails(self):
        self.env.step("fill", field_id="full_name", text="Jane Smith")
        self.env.step("fill", field_id="email", text="jane.smith@example.com")
        self.env.step("select", dropdown_id="account_type", option="personal")
        r = self.env.step("submit")
        assert r["done"] is False

    def test_full_dynamic_completion(self):
        code = self.obs["metadata"]["verification_hint"].replace(
            "Verification code: ", ""
        )
        self.env.step("fill", field_id="full_name", text="Jane Smith")
        self.env.step("fill", field_id="email", text="jane.smith@example.com")
        self.env.step("select", dropdown_id="account_type", option="business")
        self.env.step("fill", field_id="company_name", text="Acme Corp")
        self.env.step("select", dropdown_id="company_size", option="51-200")
        self.env.step("select", dropdown_id="industry", option="Technology")
        self.env.step("checkbox", checkbox_id="newsletter", value="true")
        self.env.step("fill", field_id="comments", text="Looking forward to using the platform.")
        self.env.step("verify_code", code=code)
        r = self.env.step("submit")
        assert r["done"] is True
        assert self.env.score > 0.9
