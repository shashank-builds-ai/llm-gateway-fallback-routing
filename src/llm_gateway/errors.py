"""Domain errors raised by the gateway's own components."""

from __future__ import annotations


class GatewayError(Exception):
    """Base class for expected gateway failures."""


class ProviderError(GatewayError):
    """One provider could not complete a request.

    ``retryable`` only controls retrying the *same* provider. The router
    moves on to the next provider in the route either way, because a
    malformed response or a 400 from one vendor does not mean the next
    vendor will fail too.
    """

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class BudgetExceeded(GatewayError):
    """A team's spent plus reserved amount leaves no room for a request."""


class UnknownRoute(GatewayError):
    """The requested model alias has no configured route."""


class AllProvidersFailed(GatewayError):
    """Every provider in a route failed or was skipped by its breaker."""

    def __init__(self, route: str, attempts: list[dict[str, str]]) -> None:
        super().__init__(f"all providers failed for route {route!r}")
        self.route = route
        self.attempts = attempts
