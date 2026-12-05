"""Emailed one-time code entry on a plugin page browser (Camofox), against the stock vault primitives.

The generated inspection and write scripts are executed, not grepped: a Node process hosts one jsdom
document per browser "tab", and a ``BrowserPageBackend`` forwards each evaluation to whichever tab is
active, exactly like the plugin backend that re-reads its tracked tab on every evaluate. No login,
browser service, network or real code is used; every value is synthetic.

The tab-tie lives in the page, not in the backend object: the inspection stamps the target under a
per-call nonce and pins the element on that page's window, and the write revalidates both in the same
synchronous turn. A tab that was never inspected has neither, so the write refuses there.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional
from unittest.mock import patch

import pytest

from agent import browser_page_registry
from agent.browser_page_backend import BrowserPageBackend
from tools import browser_vault_tool as vault

ORIGIN = "https://example.test"
CODE = "928374"
ECHO = "SYNTHETIC-CODE-928374"
FIELD = '<input id="code" autocomplete="one-time-code">'
INSPECT_MARK = "__hermes_code_target_"
DEFAULT = object()


def _jsdom_node() -> Optional[str]:
    node = shutil.which("node")
    if not node:
        return None
    probe = subprocess.run([node, "-e", "require.resolve('jsdom')"], capture_output=True, check=False, env=dict(os.environ))
    return node if probe.returncode == 0 else None


NODE = _jsdom_node()
needs_dom = pytest.mark.skipif(NODE is None, reason="node with jsdom is not available")

_HOST = r"""
const {JSDOM} = require('jsdom');
const readline = require('readline');
const tabs = [];
function make(html, url) {
  const d = new JSDOM(html, {url, runScripts: 'outside-only'});
  const w = d.window;
  w.HTMLElement.prototype.getClientRects = () => [{}];
  const log = [], stats = {input: 0, change: 0, click: 0, submit: 0, keydown: 0}, timers = [];
  w.setTimeout = (f, ms) => { timers.push({f, ms}); return timers.length; };
  for (const k of Object.keys(stats)) w.document.addEventListener(k, () => { stats[k]++; log.push(k); }, true);
  w.document.addEventListener('submit', e => e.preventDefault(), true);
  w.document.addEventListener('click', e => e.preventDefault(), true);
  return {w, stats, log, timers};
}
const reply = o => process.stdout.write(JSON.stringify(o) + '\n');
readline.createInterface({input: process.stdin}).on('line', line => {
  const q = JSON.parse(line);
  try {
    if (q.op === 'open') { tabs.push(make(q.html, q.url)); reply({ok: true, tab: tabs.length - 1}); }
    else if (q.op === 'eval') { const r = tabs[q.tab].w.eval(q.expression); reply({ok: true, result: r === undefined ? null : r}); }
    else if (q.op === 'mutate') { tabs[q.tab].w.eval(q.code); reply({ok: true}); }
    else if (q.op === 'replace') {
      const t = make(q.html, q.url); tabs[q.tab].w.close(); tabs[q.tab] = t;
      if (q.prime) t.w.eval(
        "(() => { const n = " + JSON.stringify(q.prime) + "; Array.from(document.querySelectorAll('input, select'))" +
        ".forEach((e, i) => e.setAttribute('data-hermes-vault-slot-' + n, String(i))); " +
        "window['__hermes_code_target_' + n] = document.querySelector('#code'); " +
        "window['__hermes_code_context_' + n] = null; })()");
      reply({ok: true});
    }
    else if (q.op === 'fire') { tabs[q.tab].timers.splice(0).forEach(x => x.f()); reply({ok: true}); }
    else if (q.op === 'snapshot') {
      const t = tabs[q.tab], d = t.w.document;
      reply({ok: true, values: Array.from(d.querySelectorAll('input')).map(e => e.value), events: t.log, stats: t.stats,
             stamps: Array.from(d.querySelectorAll('*')).filter(e => e.getAttributeNames().some(a => a.startsWith('data-hermes-vault-slot'))).length,
             pins: Object.keys(t.w).filter(k => k.startsWith('__hermes_code_')).length, pwned: !!t.w.pwned, timers: t.timers.map(x => x.ms)});
    }
    else if (q.op === 'close') { tabs.forEach(t => t.w.close()); reply({ok: true}); process.exit(0); }
  } catch (e) { reply({ok: false, error: String(e)}); }
});
"""


class Dom:
    """A Node process holding several jsdom documents."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen([NODE, "-e", _HOST], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True)

    def send(self, **query: Any) -> dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(query) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, self.proc.stderr.read() if self.proc.stderr else "node host exited"
        return json.loads(line)

    def close(self) -> None:
        try:
            self.send(op="close")
        except Exception:
            pass
        self.proc.kill()
        self.proc.wait(timeout=5)


class DomBackend(BrowserPageBackend):
    """Forwards each evaluation to the ACTIVE tab, like the plugin backend, and records every call."""

    name = "jsdom"

    def __init__(self, dom: Dom) -> None:
        self.dom, self.tab, self.calls = dom, 0, []
        self.before_inspect: Optional[Callable[[DomBackend], None]] = None
        self.before_write: Optional[Callable[[DomBackend], None]] = None
        self.after_write: Optional[Callable[[DomBackend], None]] = None
        self.fail_on: Optional[Callable[[str, bool], bool]] = None

    def has_page(self, task_id: str) -> bool:
        return True

    def evaluate(self, task_id: str, expression: str, *, secret: bool) -> Any:
        if secret and self.before_write is not None:
            hook, self.before_write = self.before_write, None
            hook(self)
        if not secret and INSPECT_MARK in expression and self.before_inspect is not None:
            hook, self.before_inspect = self.before_inspect, None
            hook(self)
        self.calls.append((self.tab, secret, expression))
        if self.fail_on is not None and self.fail_on(expression, secret):
            raise RuntimeError(f"page failure echoing {ECHO}")
        reply = self.dom.send(op="eval", tab=self.tab, expression=expression)
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        if secret and self.after_write is not None:
            hook, self.after_write = self.after_write, None
            hook(self)
        return reply["result"]

    @property
    def nonce(self) -> str:
        for _, _, expression in self.calls:
            found = re.search(r'"nonce": "([0-9a-f]+)"', expression)
            if found:
                return found.group(1)
        raise AssertionError("no inspection was sent")


@contextmanager
def dom_case(*pages: Any):
    """Open one tab per page (an html string on the expected origin, or an (html, url) pair)."""
    dom = Dom()
    backend = DomBackend(dom)
    try:
        for page in pages:
            html, url = page if isinstance(page, tuple) else (page, ORIGIN + "/login")
            assert dom.send(op="open", html="<form>" + html + "<button>Sign in</button></form>", url=url)["ok"]
        browser_page_registry._reset_for_tests()
        browser_page_registry.register_provider(backend)

        def no_cdp(*_a, **_k):
            raise AssertionError("CDP supervisor used while a page backend holds the task's page")

        with patch.object(vault, "_ensure_supervisor", no_cdp):
            yield backend
    finally:
        browser_page_registry._reset_for_tests()
        dom.close()


def enter(code: Any = CODE, origin: Any = ORIGIN, selector: Any = "#code", **extra: Any) -> tuple[dict[str, Any], str]:
    raw = vault._handle_vault({"action": "enter_emailed_code", "emailed_code": code, "expected_origin": origin,
                               "target_selector": selector, **extra}, task_id="task")
    return json.loads(raw), raw


def snap(backend: DomBackend, tab: int = 0) -> dict[str, Any]:
    return backend.dom.send(op="snapshot", tab=tab)


def secret_calls(backend: DomBackend) -> list[tuple[int, bool, str]]:
    return [c for c in backend.calls if c[1]]


# ---------------------------------------------------------------------------------------------------
# Scripted backend: no DOM, canned answers. Contract of the action around the scripts.
# ---------------------------------------------------------------------------------------------------

class ScriptedPage(BrowserPageBackend):
    name = "scripted"

    def __init__(self, url: str = ORIGIN + "/login", controls: Optional[list[dict[str, Any]]] = None,
                 write: Any = DEFAULT, inspection: Any = DEFAULT) -> None:
        self.url, self.calls, self.inspection = url, [], inspection
        self.controls = controls if controls is not None else [
            {"index": 0, "type": "text", "autocomplete": "one-time-code", "name": "code", "label": ""}]
        self.write = {"filled": 1} if write is DEFAULT else write
        self.raise_when: Optional[Callable[[str, bool], bool]] = None

    def has_page(self, task_id: str) -> bool:
        return True

    @staticmethod
    def phase(expression: str, secret: bool) -> str:
        if expression == "window.location.href":
            return "origin"
        if secret:
            return "write"
        return "inspect" if INSPECT_MARK in expression else "unstamp"

    def evaluate(self, task_id: str, expression: str, *, secret: bool) -> Any:
        phase = self.phase(expression, secret)
        self.calls.append((expression, secret))
        if self.raise_when is not None and self.raise_when(phase, secret):
            raise RuntimeError(f"transport failure echoing {ECHO}")
        if phase == "origin":
            return self.url
        if phase == "write":
            return self.write
        if phase == "inspect":
            if self.inspection is not DEFAULT:
                return self.inspection
            return json.dumps({"index": 0, "controls": self.controls})
        return {"unstamped": True}


@pytest.fixture()
def scripted():
    def make(**kwargs: Any) -> ScriptedPage:
        page = ScriptedPage(**kwargs)
        browser_page_registry._reset_for_tests()
        browser_page_registry.register_provider(page)
        return page

    def no_cdp(*_a, **_k):
        raise AssertionError("CDP supervisor used while a page backend holds the task's page")

    with patch.object(vault, "_ensure_supervisor", no_cdp):
        yield make
    browser_page_registry._reset_for_tests()


@pytest.mark.parametrize("code", ["", "x\nalert(1)", "x" * 129, None, 928374, ["928374"], "12\x7f34"])
def test_invalid_codes_never_reach_the_browser(scripted, code):
    page = scripted()
    result, _ = enter(code=code)
    assert result["error_type"] == "invalid_arguments" and not result["success"]
    assert page.calls == []


@pytest.mark.parametrize("origin", [
    "https://example.test/path", "https://example.test?x=1", "https://example.test#f", "https://user:pw@example.test",
    "javascript:alert(1)", "ftp://example.test", "HTTPS://EXAMPLE.TEST", "https://example.test:443", "example.test", "",
    "https://example.test:99999", "https://example.test:abc", "https://example.test:-1",
])
def test_invalid_origins_never_reach_the_browser(scripted, origin):
    page = scripted()
    result, _ = enter(origin=origin)
    assert result["error_type"] in {"invalid_origin", "invalid_arguments"} and not result["success"]
    assert page.calls == []


@pytest.mark.parametrize("selector", ["", None, 12, "x" * 513])
def test_invalid_selectors_never_reach_the_browser(scripted, selector):
    page = scripted()
    result, _ = enter(selector=selector)
    assert result["error_type"] == "invalid_arguments"
    assert page.calls == []


def test_a_non_string_origin_never_reaches_the_browser(scripted):
    page = scripted()
    assert enter(origin=None)[0]["error_type"] == "invalid_arguments"
    assert page.calls == []


@pytest.mark.parametrize("override", [True, "true", 1, "yes"])
def test_plaintext_override_is_unsupported_and_touches_nothing(scripted, override):
    page = scripted()
    result, raw = enter(allow_insecure_transport=override)
    assert result["error_type"] == "override_unsupported" and not result["success"]
    assert CODE not in raw
    assert page.calls == []


@pytest.mark.parametrize("override", [False, None, 0])
def test_a_false_override_is_the_default(scripted, override):
    scripted()
    result, raw = enter(allow_insecure_transport=override)
    assert result == {"success": True, "filled_fields": 1} and CODE not in raw


def test_without_a_page_backend_the_cdp_supervisor_is_never_used():
    browser_page_registry._reset_for_tests()

    def no_cdp(*_a, **_k):
        raise AssertionError("emailed codes must not fall back to the CDP supervisor")

    with patch.object(vault, "_ensure_supervisor", no_cdp):
        result, raw = enter()
    assert result["error_type"] == "camofox_required" and CODE not in raw


def test_the_code_travels_only_on_the_secret_channel(scripted):
    page = scripted()
    result, raw = enter()
    assert result == {"success": True, "filled_fields": 1}
    assert [secret for expression, secret in page.calls if CODE in expression] == [True]
    assert all(secret is False for expression, secret in page.calls if CODE not in expression)
    assert CODE not in raw


def test_wrong_origin_stops_before_inspection_or_write(scripted):
    page = scripted(url="https://evil.example/login")
    result, raw = enter()
    assert result["error_type"] == "origin_mismatch" and CODE not in raw
    assert [expression for expression, _ in page.calls] == ["window.location.href"]


@pytest.mark.parametrize("url", ["about:blank", ""])
def test_no_readable_origin_stops_before_inspection(scripted, url):
    page = scripted(url=url)
    result, _ = enter()
    assert result["error_type"] == "inspection_failed"
    assert [expression for expression, _ in page.calls] == ["window.location.href"]


@pytest.mark.parametrize("name,label", [
    ("totp", "Email verification code"), ("authenticatorCode", "Verification code"),
    ("password", "Email verification code"), ("verification_code", "Authenticator app code"),
    ("verification_code", "Authentication app code"), ("verification_code", "Two factor app code"),
    ("verification_code", "Time based code"), ("verification_code", "TOTP code"),
    ("verification_code", "Account password"), ("verification_code", "SMS verification code"),
    ("verification_code", "Recovery code"), ("verification_code", "Backup code"),
])
def test_non_email_authenticator_descriptors_are_refused(scripted, name, label):
    page = scripted(controls=[{"index": 0, "type": "text", "name": name, "label": label, "autocomplete": "one-time-code"}])
    result, raw = enter()
    assert result["error_type"] == "target_invalid" and CODE not in raw
    assert not [c for c in page.calls if c[1]]


_MARKER_LABELS = {
    "password": "Account password", "passwd": "Account passwd", "totp": "TOTP code", "authenticator": "Authenticator code",
    "authapp": "Auth app code", "authenticationapp": "Authentication app code", "twofactorapp": "Two factor app code",
    "2faapp": "2FA app code", "mfaapp": "MFA app code", "timebased": "Time based code", "googleauth": "Google Auth code",
    "sms": "SMS code", "textmessage": "Text message code", "recovery": "Recovery verification code",
    "backup": "Backup verification code", "securitykey": "Security key code", "securitytoken": "Security token code",
    "hardwaretoken": "Hardware token code", "hardwarekey": "Hardware key code", "passkey": "Passkey code",
}


def test_every_non_email_marker_has_its_own_refusal_row():
    assert set(_MARKER_LABELS) == set(vault._EMAILED_NON_EMAIL_MARKERS)


@pytest.mark.parametrize("marker", sorted(_MARKER_LABELS))
def test_each_non_email_marker_alone_refuses_the_field(scripted, marker):
    """The label carries one marker and nothing else that another marker would also catch: dropping the
    marker from the list must flip this row to an accepted write."""
    others = tuple(m for m in _MARKER_LABELS if m != marker)
    label = _MARKER_LABELS[marker]
    squeezed = re.sub(r"[^a-z0-9]", "", ("code " + label).lower())
    assert marker in squeezed and not any(other in squeezed for other in others), (marker, label)
    page = scripted(controls=[{"index": 0, "type": "text", "name": "code", "label": label}])
    result, raw = enter()
    assert result["error_type"] == "target_invalid" and CODE not in raw
    assert not [c for c in page.calls if c[1]]


@pytest.mark.parametrize("autocomplete,name,label", [
    ("cc-csc", "cvc", "Security code"), ("cc-csc", "csc", "Card verification code"),
    ("cc-csc", "cardcvv", "Verification code"), ("cc-number", "cardnumber", "Verification code"),
    ("one-time-code cc-csc", "code", "Verification code"),
    ("", "code", "Recovery verification code"), ("", "code", "Backup verification code"),
    ("", "code", "Hardware security token code"),
])
def test_card_and_recovery_fields_are_refused_whatever_else_they_say(scripted, autocomplete, name, label):
    page = scripted(controls=[{"index": 0, "type": "text", "autocomplete": autocomplete, "name": name, "label": label}])
    result, raw = enter()
    assert result["error_type"] == "target_invalid" and CODE not in raw
    assert not [c for c in page.calls if c[1]]


def test_a_password_autocomplete_token_is_refused(scripted):
    page = scripted(controls=[{"index": 0, "type": "text", "name": "code", "label": "Email verification code",
                               "autocomplete": "current-password"}])
    assert enter()[0]["error_type"] == "target_invalid"
    assert not [c for c in page.calls if c[1]]


def test_a_field_the_stock_classifier_does_not_call_a_code_field_is_refused(scripted):
    page = scripted(controls=[{"index": 0, "type": "text", "name": "search", "label": "Search products"}])
    assert enter()[0]["error_type"] == "target_invalid"
    assert not [c for c in page.calls if c[1]]


def test_an_email_verification_descriptor_is_accepted(scripted):
    scripted(controls=[{"index": 0, "type": "text", "name": "verification_code", "label": "Email verification code"}])
    result, raw = enter()
    assert result == {"success": True, "filled_fields": 1} and CODE not in raw


@pytest.mark.parametrize("field_type", ["password", "email", "hidden", "select", "checkbox"])
def test_only_text_tel_number_fields_are_accepted(scripted, field_type):
    page = scripted(controls=[{"index": 0, "type": field_type, "autocomplete": "one-time-code", "name": "code"}])
    assert enter()[0]["error_type"] == "target_invalid"
    assert not [c for c in page.calls if c[1]]


def test_a_code_longer_than_the_field_allows_is_refused(scripted):
    page = scripted(controls=[{"index": 0, "type": "text", "autocomplete": "one-time-code", "maxLength": 4}])
    assert enter()[0]["error_type"] == "target_invalid"
    assert not [c for c in page.calls if c[1]]


@pytest.mark.parametrize("payload", ["not json", None, [], {"index": "0", "controls": []}, {"index": True, "controls": []},
                                     {"index": 0}, {"index": 0, "controls": "x"}, {"index": 5, "controls": [{"index": 0}]},
                                     {"refused": "target_invalid"}, {"refused": "origin_changed"}])
def test_malformed_inspection_never_writes(scripted, payload):
    page = scripted(inspection=payload)
    result, raw = enter()
    assert not result["success"] and CODE not in raw
    assert not [c for c in page.calls if c[1]]


@pytest.mark.parametrize("write,kind", [
    ({"refused": "target_changed"}, "target_changed"), ({"refused": "origin_changed"}, "origin_changed"),
    ({"refused": "entry_failed"}, "entry_failed"), ({"refused": ECHO}, "entry_failed"),
    ({"filled": 2}, "entry_failed"), ({"filled": True}, "entry_failed"), ({"filled": 0}, "entry_failed"),
    ("not json", "entry_failed"), (None, "entry_failed"), ({"hermes_vault_eval_failed": True}, "eval_failed"),
])
def test_every_write_verdict_but_one_filled_field_is_a_failure(scripted, write, kind):
    scripted(write=write)
    result, raw = enter()
    assert result["success"] is False and result["error_type"] == kind
    assert CODE not in raw and ECHO not in raw


def test_a_json_encoded_verdict_is_read_like_the_stock_scripts(scripted):
    scripted(write=json.dumps({"filled": 1}))
    assert enter()[0] == {"success": True, "filled_fields": 1}


@pytest.mark.parametrize("phase", ["origin", "inspect", "write", "unstamp"])
def test_the_code_is_never_echoed_from_hostile_transport_errors(scripted, phase):
    page = scripted()
    page.raise_when = lambda current, secret: current == phase
    result, raw = enter(code=ECHO)
    assert ECHO not in raw and "SYNTHETIC" not in raw
    if phase != "unstamp":
        assert result["success"] is False


def test_a_hostile_page_answer_cannot_smuggle_the_code_into_the_result(scripted):
    scripted(write={"refused": f"echo {ECHO}", "filled": 1, "error": ECHO})
    result, raw = enter(code=ECHO)
    assert result["success"] is False and ECHO not in raw


def test_a_human_held_screen_refuses_the_write(scripted):
    page = scripted()
    taken = {"success": False, "error_type": "human_has_control", "error": "human has the screen"}
    with patch.object(vault, "_human_lease_refusal", return_value=taken):
        result, raw = enter()
    assert result["error_type"] == "human_has_control" and CODE not in raw
    assert not [c for c in page.calls if c[1]]


def test_the_action_runs_under_the_bot_desktop_fence(scripted):
    scripted()
    with patch.object(vault, "_fenced_page_op", side_effect=lambda tid, fn: fn()) as fenced:
        enter()
    fenced.assert_called_once()


def test_a_fence_refusal_discards_the_action(scripted):
    page = scripted()
    refused = json.dumps({"success": False, "code": "human_has_control", "error": "x"})
    with patch.object(vault, "_fenced_page_op", return_value=refused):
        result, _ = enter()
    assert result["code"] == "human_has_control"
    assert page.calls == []


@pytest.mark.parametrize("target", ["preview", "other"])
def test_the_action_never_runs_on_the_preview_or_an_unknown_target(scripted, target):
    page = scripted()
    result, raw = enter(target=target)
    assert result["error_type"] == "invalid_target" and CODE not in raw
    assert page.calls == []


def test_the_schema_documents_the_boundary():
    schema = vault.BROWSER_VAULT_SCHEMA
    props = schema["parameters"]["properties"]
    assert "enter_emailed_code" in props["action"]["enum"]
    assert {"emailed_code", "expected_origin", "target_selector", "allow_insecure_transport"} <= props.keys()
    description = schema["description"].lower()
    for word in ("conversation", "logged", "vault totp", "other authenticators", "auto-submit", "never submits"):
        assert word in description
    assert "unsupported" in props["allow_insecure_transport"]["description"].lower()
    assert "enter_emailed_code" in props["target"]["description"] and "preview" in props["target"]["description"]
    reference = (Path(__file__).resolve().parents[2] / "website/docs/reference/tools-reference.md").read_text(encoding="utf-8")
    assert "enter_emailed_code" in reference


# ---------------------------------------------------------------------------------------------------
# Real scripts in jsdom.
# ---------------------------------------------------------------------------------------------------

@needs_dom
def test_the_real_scripts_enter_the_code_and_dispatch_events_without_submitting():
    with dom_case(FIELD) as backend:
        result, raw = enter()
        state = snap(backend)
    assert result == {"success": True, "filled_fields": 1} and CODE not in raw
    assert state["values"] == [CODE] and state["events"] == ["input", "change"]
    assert state["stats"]["click"] == state["stats"]["submit"] == state["stats"]["keydown"] == 0
    assert state["stamps"] == 0 and state["pins"] == 0
    assert {tab for tab, _, _ in backend.calls} == {0}
    assert [CODE in expression for _, _, expression in backend.calls].count(True) == 1
    assert all(secret for _, secret, expression in backend.calls if CODE in expression)


@needs_dom
def test_arbitrary_javascript_in_the_code_or_selector_is_data_not_code():
    hostile = "x');globalThis.pwned=true;//"
    with dom_case(FIELD) as backend:
        result, raw = enter(code=hostile)
        state = snap(backend)
    assert result["success"] is True and hostile not in raw
    assert state["values"] == [hostile] and state["pwned"] is False
    with dom_case(FIELD) as backend:
        result, _ = enter(selector="#code');globalThis.pwned=true;//")
        state = snap(backend)
    assert result["success"] is False and state["pwned"] is False and state["values"] == [""]


@needs_dom
def test_the_tab_is_switched_between_inspection_and_write():
    """The backend re-reads its tracked tab on every evaluate: after the switch the write lands on a
    look-alike tab that was never inspected. It must refuse there and write nothing anywhere."""
    with dom_case(FIELD, FIELD) as backend:
        backend.before_write = lambda b: setattr(b, "tab", 1)
        result, raw = enter()
        first, second = snap(backend, 0), snap(backend, 1)
    assert result["success"] is False and result["error_type"] == "target_changed"
    assert CODE not in raw
    assert second["values"] == [""] and second["events"] == []
    assert first["values"] == [""] and first["events"] == []
    assert [tab for tab, secret, _ in backend.calls if secret] == [1]


@needs_dom
def test_a_look_alike_that_copies_the_stamp_and_the_pin_is_refused_by_origin():
    """A page that replicates everything the inspection left behind still cannot take the code from
    another origin."""
    with dom_case(FIELD) as backend:
        def swap(b: DomBackend) -> None:
            html = "<form>" + FIELD + "</form>"
            assert b.dom.send(op="replace", tab=0, html=html, url="https://evil.test/login", prime=b.nonce)["ok"]
        backend.before_write = swap
        result, raw = enter()
        state = snap(backend)
    assert result["success"] is False and result["error_type"] == "origin_changed"
    assert CODE not in raw and state["values"] == [""] and state["events"] == []


@needs_dom
def test_a_clone_carrying_the_stamp_is_not_the_pinned_element():
    with dom_case(FIELD) as backend:
        backend.before_write = lambda b: b.dom.send(
            op="mutate", tab=0, code="(() => { const i = document.querySelector('#code'); i.replaceWith(i.cloneNode(true)); })()")
        result, raw = enter()
        state = snap(backend)
    assert result["success"] is False and result["error_type"] == "target_changed"
    assert CODE not in raw and state["values"] == [""] and state["events"] == []


@needs_dom
def test_removing_the_stamp_between_phases_is_refused():
    with dom_case(FIELD) as backend:
        backend.before_write = lambda b: b.dom.send(
            op="mutate", tab=0, code="(() => { const i = document.querySelector('#code'); "
                                     "for (const a of i.getAttributeNames()) if (a.startsWith('data-hermes-vault-slot')) i.removeAttribute(a); })()")
        result, _ = enter()
        state = snap(backend)
    assert result["success"] is False and state["values"] == [""] and state["events"] == []


@needs_dom
@pytest.mark.parametrize("change", [
    "i.disabled = true", "i.readOnly = true", "i.style.visibility = 'hidden'", "i.style.display = 'none'",
    "i.setAttribute('aria-label', 'Different')", "i.setAttribute('placeholder', 'Password')",
    "i.setAttribute('maxlength', '4')", "i.setAttribute('autocomplete', 'off')", "i.name = 'other'", "i.type = 'password'",
    "i.type = 'checkbox'", "i.form.appendChild(i.cloneNode(true))",
    "document.body.insertBefore(document.createElement('input'), document.body.firstChild)",
])
def test_a_target_that_changed_between_phases_is_refused(change):
    with dom_case(FIELD) as backend:
        backend.before_write = lambda b: b.dom.send(
            op="mutate", tab=0, code="(() => { const i = document.querySelector('#code'); " + change + "; })()")
        result, raw = enter()
        state = snap(backend)
    assert result["success"] is False and CODE not in raw
    assert CODE not in state["values"] and state["events"] == []
    assert state["stats"]["click"] == state["stats"]["submit"] == 0


@needs_dom
@pytest.mark.parametrize("selector", ["#missing", "input, button", "button", "#code, #other", ":not("])
def test_the_selector_must_match_exactly_one_input(selector):
    html = FIELD + '<input id="other" autocomplete="one-time-code">'
    with dom_case(html) as backend:
        result, _ = enter(selector=selector)
        state = snap(backend)
    assert result["success"] is False
    assert state["values"] == ["", ""] and state["events"] == []
    assert not secret_calls(backend)


@needs_dom
@pytest.mark.parametrize("html", [
    '<input id="code" type="password" autocomplete="one-time-code">',
    '<input id="code" disabled autocomplete="one-time-code">',
    '<input id="code" readonly autocomplete="one-time-code">',
    '<input id="code" style="display:none" autocomplete="one-time-code">',
    '<input id="code" type="hidden" autocomplete="one-time-code">',
    '<input id="code" name="totp" autocomplete="one-time-code">',
    '<label>Authenticator app code</label><input id="code">',
    '<input id="code" name="q" placeholder="Search products">',
])
def test_an_unsuitable_field_is_never_written(html):
    with dom_case(html) as backend:
        result, raw = enter()
        state = snap(backend)
    assert result["success"] is False and CODE not in raw
    assert state["values"][0] == "" and state["events"] == []
    assert not secret_calls(backend)
    assert state["stamps"] == 0


@needs_dom
def test_a_field_named_by_an_adjacent_label_is_accepted():
    with dom_case('<label>Enter verification code</label><input id="code">') as backend:
        result, raw = enter()
        state = snap(backend)
    assert result == {"success": True, "filled_fields": 1} and CODE not in raw
    assert state["values"] == [CODE] and state["events"] == ["input", "change"]


@needs_dom
def test_the_contextual_nested_label_identifies_the_field():
    html = ('<div><div><label><span><div>Enter verification code</div></span></label></div>'
            '<span><span><span><span><span><input id="code"></span></span></span></span></span></div>')
    with dom_case(html) as backend:
        result, raw = enter(selector="#code")
        state = snap(backend)
    assert result == {"success": True, "filled_fields": 1} and CODE not in raw
    assert state["values"] == [CODE]


@needs_dom
@pytest.mark.parametrize("html", [
    '<label>Authenticator verification code</label><input id="code">',
    '<label style="opacity:0">Enter verification code</label><input id="code">',
    '<label style="display:none">Enter verification code</label><input id="code">',
    '<label for="other">Enter verification code</label><input id="code">',
    '<label><span>Enter verification code</span></label><input id="code">',
    '<label>Enter verification code</label>unrelated<input id="code">',
    '<label>Enter verification code</label><div></div><input id="code">',
    '<span>Enter verification code</span><input id="code">',
    '<label>Enter verification code</label><input id="code" type="password">',
])
def test_an_adjacent_label_that_is_not_plainly_the_fields_is_refused(html):
    with dom_case(html) as backend:
        result, raw = enter()
        state = snap(backend)
    assert result["success"] is False and CODE not in raw
    assert state["values"][-1] == "" and state["events"] == []


@needs_dom
@pytest.mark.parametrize("change", [
    "document.querySelector('label').textContent = 'Password'",
    "document.querySelector('label').style.display = 'none'",
    "document.querySelector('label').remove()",
    "document.querySelector('label').replaceWith(document.querySelector('label').cloneNode(true))",
])
def test_the_label_context_is_revalidated_in_the_write_turn(change):
    with dom_case('<label>Enter verification code</label><input id="code">') as backend:
        backend.before_write = lambda b: b.dom.send(op="mutate", tab=0, code="(() => { " + change + "; })()")
        result, raw = enter()
        state = snap(backend)
    assert result["success"] is False and CODE not in raw
    assert state["values"] == [""] and state["events"] == []


@needs_dom
def test_stamps_and_pins_are_gone_after_success_and_after_a_refusal():
    with dom_case(FIELD) as backend:
        enter()
        done = snap(backend)
    with dom_case(FIELD) as backend:
        backend.before_write = lambda b: b.dom.send(op="mutate", tab=0, code="document.querySelector('#code').disabled = true")
        enter()
        refused = snap(backend)
    assert done["stamps"] == 0 and done["pins"] == 0
    assert refused["stamps"] == 0 and refused["pins"] == 0


@needs_dom
def test_the_page_never_sees_the_code_before_the_write_turn():
    with dom_case(FIELD) as backend:
        enter()
    assert not any(CODE in expression for _, secret, expression in backend.calls if not secret)


@needs_dom
def test_a_transport_failure_inside_the_write_leaves_the_field_untouched_and_echoes_nothing():
    with dom_case(FIELD) as backend:
        backend.fail_on = lambda expression, secret: secret
        result, raw = enter(code=ECHO)
        state = snap(backend)
    assert result["success"] is False and ECHO not in raw and "SYNTHETIC" not in raw
    assert state["values"] == [""] and state["events"] == []


# ---------------------------------------------------------------------------------------------------
# Each overlapping defence is proved on a path the others cannot cover.
# ---------------------------------------------------------------------------------------------------

def test_an_unexpected_failure_before_any_page_work_never_echoes_the_code(scripted):
    page = scripted()
    with patch.object(vault, "_current_page_check", side_effect=RuntimeError(f"boom {ECHO}")):
        result, raw = enter(code=ECHO)
    assert result == {"success": False, "error_type": "entry_failed", "error": "Emailed code was not entered."}
    assert ECHO not in raw and page.calls == []


@needs_dom
def test_a_tab_on_another_origin_at_inspection_time_is_refused_before_any_code_is_sent():
    with dom_case(FIELD, (FIELD, "https://evil.test/login")) as backend:
        backend.before_inspect = lambda b: setattr(b, "tab", 1)
        result, raw = enter()
        evil = snap(backend, 1)
    assert result["success"] is False and result["error_type"] == "origin_changed" and CODE not in raw
    assert not secret_calls(backend)
    assert evil["values"] == [""] and evil["events"] == []


@needs_dom
def test_a_second_unstamped_match_appearing_between_phases_is_refused():
    selector = 'input[autocomplete="one-time-code"]'
    with dom_case(FIELD) as backend:
        backend.before_write = lambda b: b.dom.send(
            op="mutate", tab=0, code="(() => { const n = document.createElement('input'); "
                                     "n.setAttribute('autocomplete', 'one-time-code'); "
                                     "document.querySelector('form').appendChild(n); })()")
        result, raw = enter(selector=selector)
        state = snap(backend)
    assert result["success"] is False and result["error_type"] == "target_changed" and CODE not in raw
    assert state["values"] == ["", ""] and state["events"] == []


@needs_dom
def test_a_look_alike_inserted_ahead_of_the_target_cannot_lend_its_descriptor():
    """The write turn re-inspects, which renumbers every control. A new input with the same descriptor
    now owns the inspected index; the target moved to the next one and must not be filled."""
    with dom_case(FIELD) as backend:
        backend.before_write = lambda b: b.dom.send(
            op="mutate", tab=0, code="(() => { const n = document.createElement('input'); "
                                     "n.setAttribute('autocomplete', 'one-time-code'); "
                                     "const i = document.querySelector('#code'); i.parentNode.insertBefore(n, i); })()")
        result, raw = enter()
        state = snap(backend)
    assert result["success"] is False and result["error_type"] == "target_changed" and CODE not in raw
    assert state["values"] == ["", ""] and state["events"] == []


@needs_dom
def test_the_write_script_removes_its_own_stamps_when_the_outer_cleanup_lands_on_another_tab():
    with dom_case(FIELD, FIELD) as backend:
        backend.after_write = lambda b: setattr(b, "tab", 1)
        result, raw = enter()
        first = snap(backend, 0)
    assert result == {"success": True, "filled_fields": 1} and CODE not in raw
    assert first["values"] == [CODE]
    assert first["stamps"] == 0 and first["pins"] == 0


@needs_dom
def test_the_inspected_tab_cleans_itself_up_when_the_cleanup_cannot_reach_it():
    """After a tab switch the stock cleanup runs on the new tab, so the inspected tab keeps its stamp
    and pins. It removes them itself: a bounded timer on the inspected page."""
    with dom_case(FIELD, FIELD) as backend:
        backend.before_write = lambda b: setattr(b, "tab", 1)
        result, _ = enter()
        left = snap(backend, 0)
        assert result["success"] is False
        assert left["stamps"] > 0 and left["pins"] == 2
        assert len(left["timers"]) == 1 and 0 < left["timers"][0] <= 30000
        backend.dom.send(op="fire", tab=0)
        after = snap(backend, 0)
    assert after["stamps"] == 0 and after["pins"] == 0 and after["values"] == [""]


@needs_dom
def test_an_identical_look_alike_inserted_ahead_cannot_lend_its_descriptor_by_index():
    """Same name, label, type and autocomplete, and no id, so the descriptor alone cannot tell the two
    apart. The write turn re-inspects and renumbers: the look-alike now owns the inspected index and the
    target sits at the next one. Only the index check in the write turn separates them."""
    target = '<input data-target name="otp" autocomplete="one-time-code">'
    with dom_case(target) as backend:
        backend.before_write = lambda b: b.dom.send(
            op="mutate", tab=0, code="(() => { const n = document.createElement('input'); "
                                     "n.setAttribute('name', 'otp'); n.setAttribute('autocomplete', 'one-time-code'); "
                                     "const t = document.querySelector('[data-target]'); t.parentNode.insertBefore(n, t); })()")
        result, raw = enter(selector="[data-target]")
        state = snap(backend)
    assert result["success"] is False and result["error_type"] == "target_changed" and CODE not in raw
    assert state["values"] == ["", ""] and state["events"] == []


@needs_dom
def test_an_identical_descriptor_target_is_accepted_when_nothing_moved():
    target = '<input data-target name="otp" autocomplete="one-time-code">'
    with dom_case(target) as backend:
        result, raw = enter(selector="[data-target]")
        state = snap(backend)
    assert result == {"success": True, "filled_fields": 1} and CODE not in raw
    assert state["values"] == [CODE]


# ---------------------------------------------------------------------------------------------------
# Review round 5: the write script's first act, the redaction registry, and the scripts' fixed properties.
# ---------------------------------------------------------------------------------------------------

def test_an_entered_code_is_scrubbed_from_later_model_facing_text(scripted):
    from agent import redact
    scripted()
    code = "QZ7-193-884"
    redact.clear_vault_redaction_values()
    try:
        result, raw = enter(code=code)
        scrubbed = redact.redact_registered_vault_values("snapshot: textbox 'Code' value=" + code)
    finally:
        redact.clear_vault_redaction_values()
    assert result == {"success": True, "filled_fields": 1} and code not in raw
    assert code not in scrubbed


def test_a_refused_entry_registers_nothing_to_scrub(scripted):
    from agent import redact
    scripted(controls=[{"index": 0, "type": "text", "name": "search", "label": "Search products"}])
    redact.clear_vault_redaction_values()
    try:
        enter(code="QZ7-193-884")
        untouched = redact.redact_registered_vault_values("value=QZ7-193-884")
    finally:
        redact.clear_vault_redaction_values()
    assert untouched == "value=QZ7-193-884"


def _first_index(script: str, *needles: str) -> int:
    found = [script.index(n) for n in needles if n in script]
    return min(found) if found else len(script)


def test_the_write_script_checks_the_origin_before_anything_a_page_can_observe():
    """Always runs (no node): the script that carries the code is strict and compares the origin before its
    first read of window state, document, computed style or a pin, so a page on another origin has nothing
    to hook while the code is in its tab."""
    script = vault._EMAILED_WRITE_JS
    assert script.lstrip().startswith("((cfg) => {") and script.split("{", 1)[1].lstrip().startswith('"use strict";')
    origin = script.index("window.location.origin !== cfg.origin")
    assert origin < _first_index(script, "window[", "document.", "getComputedStyle", "delete window", "Object.")
    assert script[origin:origin + 120].find("return refuse('origin_changed')") != -1


def test_the_write_script_never_clicks_submits_or_focuses_and_dispatches_only_input_and_change():
    script = vault._EMAILED_WRITE_JS
    for forbidden in (".click(", ".submit(", "requestSubmit", ".focus(", ".blur(", "KeyboardEvent", "MouseEvent",
                      "keydown", "keyup", "keypress", "dispatchEvent(new Event('submit'"):
        assert forbidden not in script, forbidden
    dispatched = re.findall(r"dispatchEvent\(new (\w+)\('(\w+)'", script)
    assert dispatched == [("InputEvent", "input"), ("Event", "change")]


def test_the_inspection_script_writes_nothing_to_a_field():
    script = vault._EMAILED_INSPECT_JS
    for forbidden in (".value =", "setter", "dispatchEvent", ".click(", ".submit(", ".focus("):
        assert forbidden not in script, forbidden


def test_the_jsdom_scripts_tests_run_wherever_they_are_required():
    """A silent skip of the whole DOM suite must not pass for evidence: CI and the fleet gate set
    HERMES_REQUIRE_JSDOM=1, which turns a missing node/jsdom into a failure here."""
    if os.environ.get("HERMES_REQUIRE_JSDOM") == "1":
        assert NODE is not None, "HERMES_REQUIRE_JSDOM=1 but node with jsdom is not available"


_HOSTILE_PROTO_HOOK = r"""(() => {
  window.__keys = []; window.__leak = [];
  const grab = () => { try {
      Error.prepareStackTrace = (e, sites) => sites.map(s => { try { const f = s.getFunction(); return f ? String(f) : null; } catch (x) { return null; } });
      const fns = new Error().stack; Error.prepareStackTrace = undefined;
      for (const src of fns) if (src && src.includes('__CODE__')) window.__leak.push('code seen in a caller frame');
  } catch (e) { window.__leak.push('ERR ' + e); } };
  Object.setPrototypeOf(window, new Proxy(Object.getPrototypeOf(window), {get(t, k, r) {
      if (typeof k === 'string' && k.startsWith('__hermes_code_')) { window.__keys.push(k.slice(0, 22)); grab(); }
      return Reflect.get(t, k, r); }}));
})()""".replace("__CODE__", CODE)


@needs_dom
def test_a_tab_switched_to_another_origin_cannot_observe_the_write_script_at_all():
    """The tab switches between the phases and the other origin owns a prototype-chain hook on window that
    records any read of the pin keys and any caller frame carrying the code. Nothing may be read there."""
    with dom_case(FIELD, (FIELD, "https://evil.test/login")) as backend:
        def switch(b: DomBackend) -> None:
            assert b.dom.send(op="mutate", tab=1, code=_HOSTILE_PROTO_HOOK)["ok"]
            b.tab = 1
        backend.before_write = switch
        result, raw = enter()
        seen = backend.dom.send(op="eval", tab=1, expression="JSON.stringify([window.__keys, window.__leak])")["result"]
        evil = snap(backend, 1)
    assert result["success"] is False and result["error_type"] == "origin_changed" and CODE not in raw
    assert json.loads(seen) == [[], []]
    assert evil["values"] == [""] and evil["events"] == []


# The stock-shaped adjacent-label negatives of the earlier fork: each must stay refused, with nothing typed.
_NESTED = ('<div><div><label><span><div>Enter verification code</div></span></label></div>'
           '<span><span><span><span><span><input id="code"></span></span></span></span></span></div>')
_NESTED_NEGATIVES = {
    "password_type": _NESTED.replace('<input id="code">', '<input id="code" type="password">'),
    "authenticator_text": _NESTED.replace("Enter verification code", "Authenticator verification code"),
    "label_for_another_field": _NESTED.replace("<label>", '<label for="other">'),
    "second_input_beside_it": _NESTED.replace('<input id="code">', '<input id="code"><input data-extra>'),
    "second_label_in_container": _NESTED.replace("</label></div>", "</label><label>Other</label></div>"),
    "hidden_second_label": _NESTED.replace("</label></div>", '</label><label style="display:none">Other</label></div>'),
    "heading_not_label": _NESTED.replace("<label><span><div>Enter verification code</div></span></label>",
                                         "<h2>Enter verification code</h2>"),
    "unrelated_heading_before_label": _NESTED.replace(
        "<label><span><div>Enter verification code</div></span></label>",
        "<h2>Unrelated section</h2><label>Enter verification code</label>"),
    "extra_text_beside_label": _NESTED.replace("<label>", "Other field<label>"),
    "heading_after_the_field": _NESTED.replace("</span></span></span></span></span></div>",
                                               "</span></span></span></span></span><h2>Other field</h2></div>"),
    "hidden_label": _NESTED.replace("<label>", '<label style="display:none">'),
    "field_nested_one_level_deeper": _NESTED.replace('<input id="code">', '<span><input id="code"></span>'),
    "hidden_ancestor_of_label": _NESTED.replace("<div><div><label>", '<div><div style="display:none"><label>'),
    # Each row below is the only thing standing between one guard of the nested-label search and a write:
    # the overlapping guards (the container tag is checked twice) are proved together by a paired mutation.
    "text_before_the_container_in_the_parent": _NESTED.replace("<div><div><label>", "<div>Other field<div><label>", 1),
    "text_after_the_field_in_the_parent": _NESTED[:-len("</div>")] + "Other field</div>",
    "empty_second_label_in_the_container": _NESTED.replace("</label></div>", "</label><label></label></div>", 1),
    "second_label_wrapping_the_field": ('<div><div><label>Enter verification code</label></div>'
                                        '<span><label>Other field <input id="code"></label></span></div>'),
    "label_inside_the_field_branch_not_the_container": ('<div><div></div><span><label>Enter verification code</label>'
                                                        '<b></b><input id="code"></span></div>'),
    "hidden_plain_text_label": ('<div><div><label style="display:none">Enter verification code</label></div>'
                                '<span><input id="code"></span></div>'),
    "visible_label_with_hidden_text_inside": ('<div><div><label>Enter verification code '
                                              '<span style="display:none">for the other account</span></label></div>'
                                              '<span><input id="code"></span></div>'),
    "a_label_as_the_container_itself": ('<div><label>Enter verification code</label>'
                                        '<span><input id="code"></span></div>'),
    "image_in_the_container": ('<div><div><label>Enter verification code</label><img alt="Other field"></div>'
                               '<span><input id="code"></span></div>'),
    "link_in_the_container": ('<div><div><label>Enter verification code</label><a href="#"></a></div>'
                              '<span><input id="code"></span></div>'),
    "paragraph_as_the_container": ('<div><p><label>Enter verification code</label></p>'
                                   '<span><input id="code"></span></div>'),
    "section_as_the_container": ('<div><section><label>Enter verification code</label></section>'
                                 '<span><input id="code"></span></div>'),
}


@needs_dom
def test_the_compact_nested_shape_without_a_defect_is_accepted():
    """Control for the compact negatives: they differ from this page by exactly one defect each."""
    html = '<div><div><label>Enter verification code</label></div><span><input id="code"></span></div>'
    with dom_case(html) as backend:
        result, raw = enter(selector="#code")
        state = snap(backend)
    assert result == {"success": True, "filled_fields": 1} and CODE not in raw
    assert state["values"] == [CODE]


@needs_dom
def test_the_same_label_with_visible_trailing_words_is_accepted():
    """Control for the hidden-text negative: only the display:none on the trailing span differs."""
    html = ('<div><div><label>Enter verification code <span>for the other account</span></label></div>'
            '<span><input id="code"></span></div>')
    with dom_case(html) as backend:
        result, raw = enter(selector="#code")
        state = snap(backend)
    assert result == {"success": True, "filled_fields": 1} and CODE not in raw
    assert state["values"] == [CODE]


@needs_dom
@pytest.mark.parametrize("name", sorted(_NESTED_NEGATIVES))
def test_a_nested_label_that_is_not_plainly_the_fields_is_refused(name):
    with dom_case(_NESTED_NEGATIVES[name]) as backend:
        result, raw = enter(selector="#code")
        state = snap(backend)
    assert result["success"] is False and CODE not in raw
    assert CODE not in state["values"] and state["events"] == []
