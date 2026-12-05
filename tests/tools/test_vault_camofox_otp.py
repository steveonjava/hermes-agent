"""Backend-object pinning is not a proof of per-tab pinning."""
import json
from unittest.mock import patch

from tools import browser_vault_tool as vault


def test_mutable_backend_tab_can_change_while_backend_pin_is_held():
    class SwitchingPage:
        name = "camofox"
        tab = "first"

        def evaluate(self, task_id, expression, *, secret):
            return self.tab

    page = SwitchingPage()
    checked = vault._CheckedPage("https://example.test", page=page)
    with patch.object(vault, "_page_backend", return_value=page):
        with vault._pinned_page_session("task", checked) as refusal:
            assert refusal is None
            assert vault._eval_js("task", "1")["result"] == "first"
            page.tab = "second"
            assert vault._eval_js("task", "1")["result"] == "second"


def test_emailed_code_refuses_even_if_camofox_backend_has_a_page():
    with patch.object(vault, "_page_backend") as backend:
        raw = vault.browser_vault_enter_emailed_code("928374", "https://example.test", "#code", "task")
    assert json.loads(raw)["error_type"] == "emailed_code_unavailable"
    assert "928374" not in raw
    backend.assert_not_called()
