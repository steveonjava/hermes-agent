"""Fail-closed emailed-code action while the page backend lacks tab pinning."""
import json
from unittest.mock import patch

import pytest

from tools import browser_vault_tool as vault


@pytest.mark.parametrize("override", [False, True, "true", 1, None])
def test_emailed_code_refuses_without_touching_any_page_or_echoing_code(override):
    code = "SYNTHETIC-CODE-928374"
    with patch.object(vault, "_page_backend") as page, \
         patch.object(vault, "_eval_js") as inspect, \
         patch.object(vault, "_eval_js_secret") as write:
        raw = vault._handle_vault({
            "action": "enter_emailed_code", "emailed_code": code,
            "expected_origin": "https://example.test", "target_selector": "#code",
            "allow_insecure_transport": override,
        }, task_id="task")
    assert json.loads(raw)["error_type"] == "emailed_code_unavailable"
    assert code not in raw
    page.assert_not_called()
    inspect.assert_not_called()
    write.assert_not_called()


def test_emailed_code_schema_exposes_legacy_arguments_and_unavailability():
    schema = vault.BROWSER_VAULT_SCHEMA
    props = schema["parameters"]["properties"]
    assert "enter_emailed_code" in props["action"]["enum"]
    assert {"emailed_code", "expected_origin", "target_selector", "allow_insecure_transport"} <= props.keys()
    assert "unavailable" in schema["description"].lower()


@pytest.mark.parametrize("code,origin,selector", [
    ("", "https://example.test", "#code"),
    ("x\nalert(1)", "https://example.test", "#code"),
    ("x" * 129, "https://example.test", "#code"),
    (None, "https://example.test", "#code"),
    ("928374", "https://example.test/path", "#code"),
    ("928374", "https://example.test", "#code');globalThis.pwned=true;//"),
])
def test_invalid_or_script_like_inputs_never_reach_browser(code, origin, selector):
    with patch.object(vault, "_page_backend") as page, patch.object(vault, "_eval_js_secret") as write:
        raw = vault.browser_vault_enter_emailed_code(code, origin, selector)
    assert not json.loads(raw)["success"]
    page.assert_not_called()
    write.assert_not_called()
