"""Builds the configured provider adapters, in the order the gateway should try them."""

import logging
from typing import TYPE_CHECKING

import httpx
from pydantic import SecretStr

from app.config import Settings
from app.gateway.providers._http import build_timeout
from app.gateway.providers.anthropic import AnthropicAdapter
from app.gateway.providers.gemini import GeminiAdapter
from app.gateway.providers.openai import OpenAIAdapter, has_profile
from app.gateway.providers.openrouter import OpenRouterAdapter
from app.gateway.types import ProviderAdapter

if TYPE_CHECKING:
    from app.gateway.providers.mock import FailureStore

logger = logging.getLogger("saferoute.gateway")

REAL_PROVIDERS = ("openai", "anthropic", "gemini", "openrouter", "local")
MOCK_PROVIDERS = ("mock-primary", "mock-backup")


def build_adapters(
    settings: Settings, client: httpx.AsyncClient, *, failures: "FailureStore | None" = None
) -> list[ProviderAdapter]:
    """Unconfigured providers are left out. An unknown name is a typo and stops startup."""
    order = list(dict.fromkeys(n.strip() for n in settings.provider_order.split(",") if n.strip()))
    if unknown := [n for n in order if n not in REAL_PROVIDERS + MOCK_PROVIDERS]:
        raise ValueError(f"unknown provider in PROVIDER_ORDER: {', '.join(unknown)}")

    adapters = {n: a for n in order if n in REAL_PROVIDERS and (a := _real(n, settings, client))}
    # Mock text must never pass for a real answer once a production deployment has real providers.
    hide_mocks = settings.environment == "production" and bool(adapters)
    if settings.mock_providers_enabled and not hide_mocks:
        from app.gateway.providers.mock import FailureStore, MockAdapter

        store = failures if failures is not None else FailureStore()
        adapters |= {n: [MockAdapter(n, failures=store)] for n in order if n in MOCK_PROVIDERS}
    return [adapter for n in order for adapter in adapters.get(n, [])]


def _real(name: str, settings: Settings, client: httpx.AsyncClient) -> list[ProviderAdapter]:
    """Empty when unconfigured. Only OpenRouter can give more than one."""
    timeout = build_timeout(settings)
    if name == "openrouter":
        key = _secret(settings.openrouter_api_key)
        models = dict.fromkeys(m.strip() for m in settings.openrouter_models.split(","))
        return [
            OpenRouterAdapter(
                client,
                name=name if position == 1 else f"{name}-{position}",
                model=model,
                api_key=key,
                timeout=timeout,
            )
            for position, model in enumerate(filter(None, models), start=1)
            if key
        ]
    if name == "local":
        if not (settings.local_base_url and settings.local_model):
            return []
        return [
            OpenAIAdapter(
                client,
                name="local",
                base_url=settings.local_base_url,
                model=settings.local_model,
                api_key=None,
                timeout=timeout,
            )
        ]
    if name == "openai":
        cls, secret, model = OpenAIAdapter, settings.openai_api_key, settings.openai_model
    elif name == "anthropic":
        cls, secret, model = AnthropicAdapter, settings.anthropic_api_key, settings.anthropic_model
    else:
        cls, secret, model = GeminiAdapter, settings.gemini_api_key, settings.gemini_model
    key = _secret(secret)
    if not (key and model):
        return []
    if name == "openai" and not has_profile(model):
        logger.warning(
            "OPENAI_MODEL is not a model SafeRoute knows: its context window is assumed to be "
            "small, and it reasons at its default effort, which the watchdog may take for a stall",
            extra={"model": model},
        )
    return [cls(client, model=model, api_key=key, timeout=timeout)]


def _secret(value: SecretStr | None) -> str:
    """Trimmed, because a stray newline from a pasted key is an illegal header value."""
    return value.get_secret_value().strip() if value else ""
