"""A checkout that pins a catalog entry to a different repository than the published doc keeps its pin.

The published doc is regenerated often, so "newer catalog wins" alone let the doc's build of a plugin
replace a fork's deliberate build on the next install or update. These tests hold the rule and the
fork's shipped Camofox pin (the build that carries ``browser_download``)."""

from __future__ import annotations

import json

import hermes_yaml as yaml

from hermes_cli import plugin_catalog as pc

FORK = "https://github.com/fork-owner/hermes-official-plugins"
UPSTREAM = "https://github.com/NousResearch/hermes-official-plugins"
FORK_SHA, UP_SHA = "f" * 40, "a" * 40


def _entry(name="shared", repo=UPSTREAM, sha=UP_SHA, **over):
    data = {"name": name, "repo": repo, "sha": sha, "description": "d", "maintainer": "NousResearch",
            "tier": "official", "version": "1.0.0", "capabilities": {"provides_tools": ["t1"]}}
    data.update(over)
    return data


def _live_doc(tmp_path, monkeypatch, entries, removed=(), generated_at="2026-12-10T06:44:52Z"):
    cache = tmp_path / "cache" / "plugin-catalog.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"generated_at": generated_at, "entries": list(entries), "removed": list(removed)}))
    monkeypatch.setattr(pc, "_live_cache_path", lambda: cache)
    monkeypatch.setattr(pc, "LIVE_CATALOG_URL", "http://127.0.0.1:9/nope")  # never reached


def _in_tree(monkeypatch, *entries, age=-86400.0):
    parsed = [pc.entry_from_mapping(e, "t") for e in entries]
    monkeypatch.setattr(pc, "load_catalog", lambda catalog_dir=None: parsed)
    doc_time = pc._live_generated_time({"generated_at": "2026-12-10T06:44:52Z"})
    assert doc_time is not None
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: doc_time + age)  # default: tree a day OLDER


def _live(name="shared") -> pc.PluginCatalogEntry:
    entry = pc.get_live_catalog_entry(name)
    assert entry is not None
    return entry


def test_fork_repo_pin_outranks_a_newer_live_doc(tmp_path, monkeypatch):
    """The doc is newer and carries a higher version, yet the fork's repo pin is what installs."""
    _live_doc(tmp_path, monkeypatch, [_entry(version="9.9.9")])
    _in_tree(monkeypatch, _entry(repo=FORK, sha=FORK_SHA, version="1.0.0+fork"))
    entry = _live()
    assert (entry.repo, entry.sha) == (FORK, FORK_SHA)
    typed = pc.find_catalog_entry_for_user("shared")
    assert typed is not None and typed.sha == FORK_SHA


def test_repo_spelling_is_not_a_fork(tmp_path, monkeypatch):
    """``.git``, case and a trailing slash are spelling: the same repo still follows "newer wins"."""
    _live_doc(tmp_path, monkeypatch, [_entry()])
    _in_tree(monkeypatch, _entry(repo=UPSTREAM.lower() + ".git/", sha=FORK_SHA))
    assert _live().sha == UP_SHA


def test_same_repo_pins_still_follow_newer_catalog(tmp_path, monkeypatch):
    """Control: without a repo change the older checkout defers to the doc, the newer one wins."""
    _live_doc(tmp_path, monkeypatch, [_entry()])
    _in_tree(monkeypatch, _entry(sha=FORK_SHA))
    assert _live().sha == UP_SHA
    _in_tree(monkeypatch, _entry(sha=FORK_SHA), age=3600.0)
    assert _live().sha == FORK_SHA


def test_fork_pin_does_not_unblock_a_removed_entry(tmp_path, monkeypatch):
    """A doc that delists the entry by name still blocks it, whichever repo the checkout pins."""
    _live_doc(tmp_path, monkeypatch, [_entry()], removed=[{"name": "shared", "reason": "withdrawn"}])
    _in_tree(monkeypatch, _entry(repo=FORK, sha=FORK_SHA))
    assert pc.find_removed("shared") is not None
    removed = pc.match_removed("shared", pc.cached_removed_entries())
    assert removed is not None and removed.reason == "withdrawn"


def test_live_only_and_tree_only_entries_are_unchanged(tmp_path, monkeypatch):
    _live_doc(tmp_path, monkeypatch, [_entry(), _entry("live-only")])
    _in_tree(monkeypatch, _entry(repo=FORK, sha=FORK_SHA), _entry("tree-only", repo=FORK, sha=FORK_SHA))
    names = {e.name: e.sha for e in pc.load_catalog_live()}
    assert names == {"shared": FORK_SHA, "live-only": UP_SHA}  # the merge serves the doc's entry list


def test_shipped_camofox_entry_is_the_download_build():
    """The fork's Camofox pin is its own build, at an exact commit, and declares browser_download, so the
    capability-widening consent on repin names the new tool. Tier stays official, which keeps the
    browser_vault page-backend provenance rule satisfied for catalog installs at this pin."""
    raw = yaml.safe_load((pc.get_catalog_dir() / "camofox.yaml").read_text(encoding="utf-8"))
    entry = pc.entry_from_mapping(raw, "camofox.yaml")
    assert entry is not None and pc._SHA_RE.match(entry.sha)
    assert pc._normalize_repo(entry.repo) != pc._normalize_repo(UPSTREAM)
    assert entry.subdir == "camofox" and entry.tier == "official"
    assert "browser_download" in entry.capabilities.provides_tools
    assert {"browser_navigate", "browser_snapshot", "browser_vision"} <= set(entry.capabilities.provides_tools)
    for url in (entry.image, entry.docs_url):
        assert pc._normalize_repo(entry.repo).split("/", 1)[1].split("/")[0] in url.lower()
    assert entry.sha in entry.image  # the card image is pinned like the code


def test_shipped_camofox_pin_survives_a_newer_upstream_doc(tmp_path, monkeypatch):
    """End to end over the real in-tree file: a fresh doc naming upstream's camofox at a newer version
    does not replace the shipped fork pin."""
    shipped = pc.get_catalog_entry("camofox")
    assert shipped is not None
    _live_doc(tmp_path, monkeypatch, [_entry("camofox", subdir="camofox", version="99.0.0")],
              generated_at="2099-01-01T00:00:00Z")
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: 0.0)
    assert _live("camofox").sha == shipped.sha
