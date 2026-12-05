"""Fork-retained runtime-binding contract on the gateway-owned session paths upstream added: legacy
adoption, the named-route rung, the shared kwargs projection and the managed worker's route. A present
binding is authority the executing agent must enforce; the trusted capability map must reach it too."""
import json
from types import SimpleNamespace

import pytest

from hermes_cli.runtime_binding import RuntimeBinding, runtime_binding_state

KEY = 'sk-probe-0123456789abcdef'


def _config(transport='anthropic_messages', caps=True):
    entry = {'api': 'https://alpha.example/v1', 'default_model': 'm1', 'api_key': KEY, 'transport': transport}
    if caps:
        entry['capabilities'] = {'anthropic_signed_thinking': True}
    return {'model': {'provider': 'custom:alpha', 'default': 'm1'}, 'providers': {'alpha': entry}}


def _policy(config, **request):
    return SimpleNamespace(request_json=json.dumps(request), config=lambda: config,
                           effective=lambda authority=None, secrets=True: (config, 'm1'))


def test_named_route_stamps_the_binding_the_public_resolver_would(tmp_path, monkeypatch):
    from gateway.session_worker_construct import route_runtime
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = _config()
    pinned, _ = route_runtime(_policy(config), config, 'm1', KEY)
    assert pinned['runtime_binding'] == RuntimeBinding('custom', 'custom:alpha', 'key_override')
    unpinned, _ = route_runtime(_policy(config), config, 'm1', None)
    assert unpinned['runtime_binding'].credential_policy == 'native'
    from hermes_cli.runtime_binding import allows_credential_refresh
    assert not allows_credential_refresh(pinned['runtime_binding'])


def test_runtime_agent_kwargs_forward_only_trusted_boolean_capabilities():
    from gateway.run import _runtime_agent_kwargs
    runtime = {'provider': 'custom', 'capabilities': {'anthropic_signed_thinking': True, 'junk': 'x', 3: True}}
    assert _runtime_agent_kwargs(runtime)['capabilities'] == {'anthropic_signed_thinking': True}
    assert _runtime_agent_kwargs({'provider': 'custom'})['capabilities'] == {}


def test_managed_worker_route_carries_capabilities_and_a_pinned_binding(tmp_path, monkeypatch):
    from gateway.session_worker_construct import worker_route
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = _config()
    route = worker_route(_policy(config), {'api_key': KEY})
    assert route['capabilities'] == {'anthropic_signed_thinking': True}
    assert route['runtime_binding'] == RuntimeBinding('custom', 'custom:alpha', 'key_override')
    assert route['requested_provider'] == 'custom:alpha' and route['provider'] == 'custom'
    from hermes_cli.runtime_provider import frozen_runtime_config
    from hermes_cli.runtime_provider_custom import _validate_runtime_binding
    with frozen_runtime_config(config):  # the agent's own construction-time check accepts the pair
        _validate_runtime_binding(route['runtime_binding'], route['provider'], route['requested_provider'])
    unpinned = worker_route(_policy(config), {'api_key': None})
    assert 'runtime_binding' not in unpinned and unpinned['capabilities'] == {'anthropic_signed_thinking': True}


def _row(model_config, **extra):
    base = dict(cwd=None, model='m1', model_config=model_config, billing_provider=None, billing_base_url=None,
                source='cli', session_id='old')
    return SimpleNamespace(**{**base, **extra})


@pytest.mark.parametrize('policy, expect_url', [('native', False), ('named_nonpool', False), ('route_override', True)])
def test_legacy_adoption_keeps_the_persisted_identity(tmp_path, monkeypatch, policy, expect_url):
    from gateway.session_local_migration import legacy_runtime_binding
    binding = RuntimeBinding('custom', 'custom:alpha', policy)
    row = _row({'runtime_binding': runtime_binding_state(binding), 'provider': 'custom',
                'base_url': 'https://stale.example/v1'})
    assert legacy_runtime_binding(row) == binding


def test_legacy_binding_reader_fails_closed_on_malformed_and_is_none_when_absent():
    from gateway.session_local_migration import legacy_runtime_binding
    assert legacy_runtime_binding(_row({'provider': 'custom', 'base_url': 'https://x.example/v1'})) is None
    for bad in ({'version': 99}, {}, {'version': 1, 'provider': 'custom', 'requested_provider': 'custom:a',
                                      'credential_policy': 'bogus'}, 'text'):
        with pytest.raises(ValueError):
            legacy_runtime_binding(_row({'runtime_binding': bad}))


def _adopt(monkeypatch, model_config):
    """Real ``resolve_local_target`` -> ``adopt_legacy_session`` on a seeded legacy row; returns the
    resolved ``(model, base_url, api_key, runtime_binding)`` the adopted session's next turn would run."""
    import asyncio
    from gateway import run
    from gateway.session_local_migration import resolve_local_target
    from hermes_constants import get_hermes_home
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.test_session_follow_profile_config import _owner
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(run, '_hermes_home', home)
    (home / 'config.yaml').write_text(json.dumps(_config(transport='chat_completions', caps=False)))
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None

    async def go():
        try:
            seed_session(authority.persistence, 'old-tui', 'tui', cwd=str(home), model='m1', model_config=model_config)
            authority.persistence.sessions.end('old-tui', 'tui_close')
            authority._native_legacy_transports = {owner.actor.transport_id: owner.actor}
            live = authority.sessions[resolve_local_target(authority, owner.actor, 'old-tui').session_id]
            from gateway.run_turn_prepare import GatewayTurnPrepareMixin
            model, runtime = GatewayTurnPrepareMixin._resolve_session_agent_runtime(runner, source=live.source)
            return model, runtime.get('base_url'), runtime.get('runtime_binding')
        finally:
            await owner.close()
            store.close_all_db_handles()
    return asyncio.run(go())


def test_adopting_a_legacy_row_with_a_binding_runs_on_its_identity_not_the_stale_endpoint(monkeypatch):
    state = runtime_binding_state(RuntimeBinding('custom', 'custom:alpha', 'native'))
    model, base_url, binding = _adopt(monkeypatch, {'runtime_binding': state, 'provider': 'custom',
                                                    'base_url': 'https://stale.example/v1'})
    assert base_url == 'https://alpha.example/v1' and model == 'm1'
    assert binding is not None and binding.requested_provider == 'custom:alpha'


def test_adopting_a_legacy_row_that_pinned_its_key_refuses_until_the_key_is_supplied(monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    state = runtime_binding_state(RuntimeBinding('custom', 'custom:alpha', 'key_override'))
    with pytest.raises(AuthorityRefusal, match='invalid_params'):
        _adopt(monkeypatch, {'runtime_binding': state, 'provider': 'custom', 'base_url': 'https://alpha.example/v1'})


def test_adopting_a_legacy_row_with_a_malformed_binding_refuses(monkeypatch):
    with pytest.raises(ValueError):
        _adopt(monkeypatch, {'runtime_binding': {'version': 99}, 'provider': 'custom'})


def test_pooled_named_route_builds_a_real_agent_with_its_binding(tmp_path, monkeypatch):
    """A named provider served from its credential pool returns no requested identity; the route stamps
    one with its binding so the real constructor accepts the pair instead of refusing it as contradictory."""
    import hermes_cli.runtime_provider as rp
    from gateway.run import _runtime_agent_kwargs
    from gateway.session_worker_construct import route_runtime
    from tests.gateway.test_runtime_binding_integration import _real_runtime_agent
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = _config(transport='chat_completions', caps=False)
    pooled = {'provider': 'custom', 'base_url': 'https://alpha.example/v1', 'api_mode': 'chat_completions',
              'api_key': 'sk-pool-0123456789abcdef', 'source': 'pool:custom:alpha', 'credential_pool': None}
    monkeypatch.setattr(rp, '_try_resolve_from_custom_pool', lambda *a, **k: dict(pooled))
    runtime, _ = route_runtime(_policy(config), config, 'm1', None)
    assert runtime['requested_provider'] == 'custom:alpha'
    kwargs = _runtime_agent_kwargs(runtime)
    from hermes_cli.runtime_provider import frozen_runtime_config
    with frozen_runtime_config(config):
        agent = _real_runtime_agent(kwargs)
    try:
        assert agent.requested_provider == 'custom:alpha' and agent.runtime_binding.credential_policy == 'native'
    finally:
        agent.client.close()


@pytest.mark.parametrize('policy, base_url', [('named_nonpool', 'https://alpha.example/v1'),
                                              ('named_nonpool', None), ('route_override', None)])
def test_adoption_refuses_a_saved_credential_policy_it_cannot_reproduce(monkeypatch, policy, base_url):
    """Resolution re-derives native or route_override from the launch request, so a saved policy it
    could not reproduce must refuse rather than silently come back as native (pool discovery allowed)."""
    from persistence.core.errors import AuthorityRefusal
    state = runtime_binding_state(RuntimeBinding('custom', 'custom:alpha', policy))
    saved = {'runtime_binding': state, 'provider': 'custom'}
    if base_url:
        saved['base_url'] = base_url
    with pytest.raises(AuthorityRefusal, match='invalid_params'):
        _adopt(monkeypatch, saved)


def test_adoption_restores_a_route_override_with_its_recorded_endpoint(monkeypatch):
    state = runtime_binding_state(RuntimeBinding('custom', 'custom:alpha', 'route_override'))
    _, base_url, binding = _adopt(monkeypatch, {'runtime_binding': state, 'provider': 'custom',
                                                    'base_url': 'https://alpha.example/v1'})
    assert base_url == 'https://alpha.example/v1' and binding.credential_policy == 'route_override'


def test_managed_worker_native_route_keeps_identity_and_selected_pool(tmp_path, monkeypatch):
    import hermes_cli.runtime_provider as rp
    from gateway.session_worker_construct import worker_route
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = _config(transport='chat_completions', caps=False)
    pool = object()
    monkeypatch.setattr(rp, '_try_resolve_from_custom_pool', lambda *a, **k: {
        'provider': 'custom', 'base_url': 'https://alpha.example/v1', 'api_mode': 'chat_completions',
        'api_key': 'sk-pool-0123456789abcdef', 'source': 'pool:custom:alpha', 'credential_pool': pool})
    route = worker_route(_policy(config), {'api_key': None})
    assert route['credential_pool'] is pool and route['requested_provider'] == 'custom:alpha'
    assert 'runtime_binding' not in route  # native: absence already means native pool discovery
    pinned = worker_route(_policy(config), {'api_key': KEY})  # a pinned key never borrows the pool
    assert 'credential_pool' not in pinned and pinned['runtime_binding'].credential_policy == 'key_override'


def test_adoption_refuses_a_built_in_providers_route_override(monkeypatch):
    """Resolution derives a route override only for a named provider entry; a built-in provider's saved
    override would come back as native, so adoption refuses it instead of downgrading it."""
    from persistence.core.errors import AuthorityRefusal
    state = runtime_binding_state(RuntimeBinding('deepseek', 'deepseek', 'route_override'))
    with pytest.raises(AuthorityRefusal, match='invalid_params'):
        _adopt(monkeypatch, {'runtime_binding': state, 'provider': 'deepseek',
                             'base_url': 'https://api.deepseek.example/v1'})


def test_managed_worker_auto_selected_pool_reaches_the_real_agent(tmp_path, monkeypatch):
    """The worker constructs as ``auto`` while the resolved route's pool belongs to the resolved provider;
    the route names that provider so the constructor keeps the pool instead of dropping it."""
    import hermes_cli.runtime_provider as rp
    from gateway.session_worker_construct import worker_route
    from tests.gateway.test_runtime_binding_integration import _real_runtime_agent
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    pool = SimpleNamespace(provider='deepseek')
    runtime = {'provider': 'deepseek', 'requested_provider': 'deepseek', 'base_url': 'https://api.deepseek.example/v1',
               'api_mode': 'chat_completions', 'api_key': 'sk-pool-0123456789abcdef', 'credential_pool': pool}
    monkeypatch.setattr(rp, 'resolve_runtime_with_fallback', lambda *a, **k: (dict(runtime), None))
    config = {'model': {'provider': 'auto', 'default': 'm1'}}
    route = worker_route(_policy(config), {'api_key': None, 'provider': 'auto'})
    assert route['provider'] == 'deepseek' and route['credential_pool'] is pool
    agent = _real_runtime_agent({**runtime, **route, 'provider': route['provider']})
    try:
        assert agent._credential_pool is pool
    finally:
        agent.client.close()
    # a pool that already matches the worker's own label is passed without renaming the provider
    named = worker_route(_policy(_config(transport='chat_completions', caps=False)), {'api_key': None, 'provider': 'custom:alpha'})
    assert 'provider' not in named
