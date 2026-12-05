"""Backend-object pinning is not a proof of per-tab pinning."""
import json
import shutil
import subprocess
from unittest.mock import patch

import pytest

from agent.browser_page_backend import BrowserPageBackend
from agent.vault_login_classifier import build_inspection_js
from tests.agent.test_vault_fill_scripts import _FAKE_DOM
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


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_stock_cleanup_cannot_reach_original_tab_after_backend_switch():
    """The stock cleanup is best effort: its backend does not expose a tab address.

    This is not an emailed-code implementation; it qualifies a cleanup limitation that a
    future success path must handle. The real inspection and cleanup scripts execute on
    two isolated instances of the stock tests' synthetic DOM.
    """
    node = shutil.which("node")
    dom = _FAKE_DOM + r'''
add(document, 'input', {type: 'text', name: 'otp', id: 'code', labels: [],
  disabled: false, readOnly: false, maxLength: 6,
  getClientRects() { return [{}]; }, getRootNode() { return document; }});
globalThis.getComputedStyle = () => ({display: 'block', visibility: 'visible'});
'''
    harness = r'''
const vm = require('vm'), readline = require('readline');
const base = JSON.parse(process.argv[1]);
const tabs = [vm.createContext({process}), vm.createContext({process})];
for (const tab of tabs) vm.runInContext(base, tab);
readline.createInterface({input: process.stdin}).on('line', line => {
  const request = JSON.parse(line);
  try {
    const result = vm.runInContext(request.expression, tabs[request.tab]);
    console.log(JSON.stringify({result}));
  } catch (e) { console.log(JSON.stringify({error: String(e)})); }
});
'''
    with subprocess.Popen([node, "-e", harness, json.dumps(dom)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        class MutableBackend(BrowserPageBackend):
            name = "synthetic"
            tab = 0

            def has_page(self, task_id):
                return True

            def evaluate(self, task_id, expression, *, secret):
                proc.stdin.write(json.dumps({"tab": self.tab, "expression": expression}) + "\n")
                proc.stdin.flush()
                reply = json.loads(proc.stdout.readline())
                assert "error" not in reply, reply.get("error")
                return reply["result"]

        page = MutableBackend()
        checked = vault._CheckedPage("https://example.test", page=page)
        with patch.object(vault, "_page_backend", return_value=page):
            with vault._pinned_page_session("task", checked) as refusal:
                assert refusal is None
                with vault._stamps_removed("task", "n1"):
                    inspection = vault._eval_js("task", build_inspection_js("n1"))
                    assert inspection["success"]
                    page.tab = 1
        page.tab = 0
        assert page.evaluate("task", "document.children[0].getAttribute('data-hermes-vault-slot-n1')", secret=False) == "0"
        page.tab = 1
        assert page.evaluate("task", "document.children[0].getAttribute('data-hermes-vault-slot-n1')", secret=False) is None
        proc.stdin.close()
        proc.wait(timeout=5)


def test_emailed_code_refuses_even_if_camofox_backend_has_a_page():
    with patch.object(vault, "_page_backend") as backend:
        raw = vault.browser_vault_enter_emailed_code("928374", "https://example.test", "#code", "task")
    assert json.loads(raw)["error_type"] == "emailed_code_unavailable"
    assert "928374" not in raw
    backend.assert_not_called()
