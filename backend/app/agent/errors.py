"""Errors the agent raises for a caller's request. The API layer maps them to HTTP."""


class AgentError(Exception):
    status = 400
    type = "invalid_request"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFound(AgentError):
    """Also used when the item belongs to someone else, so its existence is not revealed."""

    status = 404
    type = "not_found"


class Conflict(AgentError):
    status = 409
    type = "conflict"


class Expired(AgentError):
    status = 410
    type = "approval_expired"


class TooManyRuns(AgentError):
    status = 429
    type = "too_many_active_runs"
