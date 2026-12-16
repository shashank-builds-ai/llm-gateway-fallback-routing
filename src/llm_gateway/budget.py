"""Per-team budget accounting with reservations.

A request first *reserves* an estimated cost, so concurrent requests
cannot all pass the same check against the same remaining budget. When
a provider finally answers, the reservation is settled exactly once at
the actual cost of the reported token usage; when every provider fails,
it is released. Retries and fallbacks happen inside one reservation, so
they cannot double-charge a team. Money is ``Decimal`` throughout.

The ledger is in-memory and resets on restart (see README limitations).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from decimal import Decimal

from llm_gateway.errors import BudgetExceeded


def token_cost(
    prompt_tokens: int,
    completion_tokens: int,
    input_usd_per_1k: float,
    output_usd_per_1k: float,
) -> Decimal:
    return (
        Decimal(prompt_tokens) * Decimal(str(input_usd_per_1k)) / Decimal(1000)
        + Decimal(completion_tokens) * Decimal(str(output_usd_per_1k)) / Decimal(1000)
    )


@dataclass
class Reservation:
    team_id: str
    amount: Decimal
    settled: bool = False


@dataclass
class _Account:
    limit: Decimal
    spent: Decimal = Decimal(0)
    reserved: Decimal = Decimal(0)


class BudgetLedger:
    def __init__(self, limits_usd: dict[str, float]) -> None:
        self._accounts = {t: _Account(Decimal(str(v))) for t, v in limits_usd.items()}
        self._lock = threading.Lock()

    def reserve(self, team_id: str, amount: Decimal) -> Reservation:
        with self._lock:
            account = self._accounts[team_id]
            if account.spent + account.reserved + amount > account.limit:
                raise BudgetExceeded(
                    f"team {team_id!r} budget exhausted: spent {account.spent}, "
                    f"reserved {account.reserved}, limit {account.limit} USD"
                )
            account.reserved += amount
            return Reservation(team_id=team_id, amount=amount)

    def commit(self, reservation: Reservation, actual: Decimal) -> None:
        """Settle a reservation at the actual cost. Only once, ever."""
        with self._lock:
            self._settle(reservation)
            self._accounts[reservation.team_id].spent += actual

    def release(self, reservation: Reservation) -> None:
        with self._lock:
            self._settle(reservation)

    def _settle(self, reservation: Reservation) -> None:
        if reservation.settled:
            raise ValueError("reservation already settled")
        reservation.settled = True
        self._accounts[reservation.team_id].reserved -= reservation.amount

    def snapshot(self, team_id: str) -> dict[str, float]:
        with self._lock:
            a = self._accounts[team_id]
            return {
                "budget_usd": float(a.limit),
                "spent_usd": float(a.spent),
                "reserved_usd": float(a.reserved),
                "remaining_usd": float(a.limit - a.spent - a.reserved),
            }
