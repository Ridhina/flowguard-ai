"""Smoke test for the Streamlit UI using Streamlit AppTest."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from core.config import PROJECT_ROOT


def test_ui_renders_loads_sample_and_reports_missing_key(monkeypatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run()
    assert not at.exception

    # Load first gold sample
    at.selectbox[0].set_value("HR Employee Leave Request (Human Resources)").run()
    at.button[0].click().run()
    assert at.text_input[0].value == "HR Employee Leave Request"

    # Submitting without an API key should surface a clear UI error, not an exception
    at.button[1].click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert "Missing LLM_API_KEY" in at.error[0].value
