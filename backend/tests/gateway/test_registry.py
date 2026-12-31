import httpx
import pytest

from app.config import Settings
from app.gateway.providers.registry import build_adapters

KEYS = {"openai_api_key": "k1", "anthropic_api_key": "k2", "gemini_api_key": "k3"}
LOCAL = {"local_base_url": "http://localhost:8001/v1", "local_model": "llama-test"}


def names(**overrides) -> list[str]:
    settings = Settings(_env_file=None, **overrides)
    return [a.name for a in build_adapters(settings, httpx.AsyncClient())]


@pytest.fixture(autouse=True)
def no_provider_environment(monkeypatch):
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def test_unconfigured_providers_are_left_out():
    assert names(mock_providers_enabled=False) == []
    assert names(anthropic_api_key="k", mock_providers_enabled=False) == ["anthropic"]
    assert names(openai_api_key="  ", mock_providers_enabled=False) == []
    assert names(local_model="m", mock_providers_enabled=False) == []


def test_configured_order_is_kept_and_duplicates_are_dropped():
    order = "local, gemini,openai,gemini,mock-backup"
    assert names(provider_order=order, **KEYS, **LOCAL) == [
        "local",
        "gemini",
        "openai",
        "mock-backup",
    ]


def test_default_models():
    settings = Settings(_env_file=None, mock_providers_enabled=False, **KEYS)
    assert [a.model for a in build_adapters(settings, httpx.AsyncClient())] == [
        "gpt-6-luna",
        "claude-haiku-5-5",
        "gemini-3.5-flash-lite",
    ]


def test_an_unknown_name_stops_startup():
    with pytest.raises(ValueError, match="opnai"):
        names(provider_order="opnai,anthropic")


def test_mocks_are_hidden_in_production_only_when_a_real_provider_exists():
    mocks = ["mock-primary", "mock-backup"]
    assert names(environment="production") == mocks
    assert names(environment="production", openai_api_key="k") == ["openai"]
    assert names(openai_api_key="k") == ["openai", *mocks]


def test_mocks_share_the_given_failure_store(monkeypatch):
    from app.gateway.providers import mock

    seen = []

    class Recorder:
        def __init__(self, name, *, failures):
            self.name = name
            seen.append(failures)

    monkeypatch.setattr(mock, "MockAdapter", Recorder)
    store = mock.FailureStore()
    build_adapters(Settings(_env_file=None), httpx.AsyncClient(), failures=store)
    assert len(seen) == 2 and all(s is store for s in seen)


def test_each_openrouter_model_is_a_separate_provider():
    settings = Settings(
        _env_file=None,
        mock_providers_enabled=False,
        openrouter_api_key="k",
        openrouter_models="a/one, b/two:free,,a/one",
        openai_api_key="k",
    )
    adapters = build_adapters(settings, httpx.AsyncClient())
    assert [(a.name, a.model) for a in adapters] == [
        ("openai", "gpt-6-luna"),
        ("openrouter", "a/one"),
        ("openrouter-2", "b/two:free"),
    ]


def test_openrouter_needs_a_key():
    assert names(mock_providers_enabled=False, openrouter_api_key=" ") == []


def test_an_unknown_openai_model_is_reported_at_startup(caplog):
    names(openai_api_key="k")
    assert caplog.records == []
    names(openai_api_key="k", openai_model="gpt-9-new")
    assert [r.model for r in caplog.records] == ["gpt-9-new"]


def test_only_the_direct_openai_endpoint_lacks_tools_for_some_models():
    settings = Settings(
        _env_file=None,
        mock_providers_enabled=False,
        openai_api_key="k",
        openai_model="gpt-6-astra",
        openrouter_api_key="k",
        openrouter_models="openai/gpt-6-astra",
    )
    direct, routed = build_adapters(settings, httpx.AsyncClient())
    assert (direct.supports_tools, routed.supports_tools) == (False, True)
