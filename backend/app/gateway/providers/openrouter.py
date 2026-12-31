"""OpenRouter: one key for many vendors' models, over an extended Chat Completions format.

API reference checked 2026-12-31:
https://openrouter.ai/docs/api_reference/errors-and-debugging
https://openrouter.ai/docs/guides/administration/usage-accounting

Each configured model is a separate provider to the gateway, so one key is enough for failover
between models. They still share one account: if OpenRouter itself is down or its key is rejected,
all of them fail.
"""

from collections.abc import Mapping
from typing import Any

import httpx

from app.gateway.providers._http import HttpCall, kind_for_status
from app.gateway.providers.openai import OpenAIAdapter, profile_for
from app.gateway.types import ChatRequest, ErrorKind, ProviderError

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_KINDS = {
    "context_length_exceeded": ErrorKind.CONTEXT_LENGTH,
    "authentication": ErrorKind.AUTH,
    "not_found": ErrorKind.AUTH,
    "payment_required": ErrorKind.RATE_LIMITED,
    "rate_limit_exceeded": ErrorKind.RATE_LIMITED,
    # Another provider is not tried after a content block: failover must not be a way around one.
    "content_policy_violation": ErrorKind.BAD_REQUEST,
    "refusal": ErrorKind.BAD_REQUEST,
}
_SPENT_BUDGETS = {
    "openrouter_guardrail_budget",
    "openrouter_workspace_budget",
    "openrouter_key_limit",
}
_IN_FLIGHT_BUDGET = "openrouter_in_flight_budget"


class OpenRouterAdapter(OpenAIAdapter):
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        model: str,
        api_key: str,
        timeout: httpx.Timeout,
        name: str = "openrouter",
    ) -> None:
        openai_profile = profile_for(model.removeprefix("openai/"))
        super().__init__(
            client,
            name=name,
            base_url=OPENROUTER_BASE_URL,
            model=model,
            api_key=api_key,
            timeout=timeout,
            context_window=openai_profile.context_window,
        )
        # OpenAI models hide their reasoning, which the watchdog would take for a stall. Other
        # models stream theirs, and some reject being told not to reason, so they keep defaults.
        self._effort = openai_profile.effort
        self.supports_tools = True  # OpenRouter can use OpenAI's other endpoint

    def _build(self, request: ChatRequest) -> HttpCall:
        call = super()._build(request)
        if self._effort:
            call.body["reasoning"] = {"effort": self._effort}
        return call

    def _refine(self, kind: ErrorKind, error: dict[str, Any]) -> ErrorKind:
        metadata = _metadata(error)
        if refined := _KINDS.get(str(metadata.get("error_type"))):
            return refined
        if "flagged_input" in metadata:  # moderation, sent as a 403
            return ErrorKind.BAD_REQUEST
        code = error.get("code")  # the HTTP status, repeated in errors sent inside a stream
        if isinstance(code, int):
            kind = kind_for_status(code)
        return super()._refine(kind, error)

    def _is_billing(self, error: dict[str, Any]) -> bool:
        metadata = _metadata(error)
        return (
            metadata.get("limit_source") in _SPENT_BUDGETS
            or metadata.get("error_type") == "payment_required"
            or error.get("code") == 402
        )

    def _error(
        self,
        error: dict[str, Any],
        status: int | None,
        headers: Mapping[str, str] | None = None,
    ) -> ProviderError:
        if _metadata(error).get("limit_source") == _IN_FLIGHT_BUDGET:
            # Too much running at once, not an empty balance: a short wait is enough.
            status, error = 429, {"message": error.get("message")}
        return super()._error(error, status, headers)


def _metadata(error: dict[str, Any]) -> dict[str, Any]:
    metadata = error.get("metadata")
    return metadata if isinstance(metadata, dict) else {}
