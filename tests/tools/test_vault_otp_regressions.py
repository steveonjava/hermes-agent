"""OTP tab probing against the vault's synthetic DOM, including open shadow roots."""

import json
import shutil
import subprocess

import pytest

from tests.agent.test_vault_fill_scripts import _FAKE_DOM
from tools import browser_vault_tool as vault

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(not NODE, reason="node is not installed")


def run_probe(setup):
    script = _FAKE_DOM + setup + "\n__write(__byValue(" + vault._TAB_PROBES["otp"] + "));\n"
    proc = subprocess.run([NODE, "-e", script], text=True, capture_output=True, check=True, timeout=30)
    return json.loads(proc.stdout)


def test_otp_tab_probe_recognizes_labels_inside_open_shadow_roots():
    setup = r'''
const originalQuery = Root.prototype.querySelectorAll;
Root.prototype.querySelectorAll = function(sel) {
  if (sel.startsWith('input[')) return this.all().filter(n => n.tagName === 'INPUT' &&
    /otp|code|totp/i.test([n.name, n.id, n.getAttribute('autocomplete'), n.getAttribute('aria-label')].join(' ')));
  return originalQuery.call(this, sel);
};
const host = shadowHost(document);
const root = host.shadowRoot;
add(root, "input", {type: "text", name: "", id: "v", labels: [{textContent: "Magic Code"}],
  disabled: false, readOnly: false, getClientRects() { return [{}]; }, getRootNode() { return root; }});
globalThis.getComputedStyle = () => ({display: "block", visibility: "visible"});
'''
    assert run_probe(setup) is True


@pytest.mark.parametrize(("attrs", "label", "hidden", "expected"), [
    ({}, "Magic Code", False, True),
    ({"placeholder": "Magic Code"}, "", False, True),
    ({"title": "Magic Code"}, "", False, True),
    ({"aria-label": "Magic Code"}, "", False, True),
    ({"autocomplete": "off one-time-code"}, "", False, True),
    ({}, "Magic Code promo discount", False, False),
    ({"placeholder": "Search products"}, "", False, False),
    ({"title": "Magic Code", "disabled": True}, "", False, False),
    ({"title": "Magic Code", "readonly": True}, "", False, False),
    ({"title": "Magic Code"}, "", True, False),
])
def test_otp_tab_probe_descriptor_and_visibility_cases(attrs, label, hidden, expected):
    config = json.dumps({"attrs": attrs, "label": label, "hidden": hidden})
    setup = r'''
const cfg = CONFIG;
const input = add(document, 'input', {type: 'text', name: '', id: '',
  disabled: !!cfg.attrs.disabled, readOnly: !!cfg.attrs.readonly,
  labels: cfg.label ? [{textContent: cfg.label}] : [],
  getClientRects() { return cfg.hidden ? [] : [{}]; }, getRootNode() { return document; }});
for (const [key, value] of Object.entries(cfg.attrs)) if (typeof value === 'string') input.setAttribute(key, value);
globalThis.getComputedStyle = () => ({display: cfg.hidden ? 'none' : 'block', visibility: 'visible'});
'''.replace("CONFIG", config)
    assert run_probe(setup) is expected
