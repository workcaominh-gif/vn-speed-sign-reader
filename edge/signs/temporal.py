"""Speed limit in force from per-frame sign reads. Pure Python, standard library only (ports to Swift and Kotlin).

A single frame's read is never announced. A limit is announced only when, inside the last `window_s`, at least
`n_consistent` confident reads (probability ≥ `min_conf`) gave the same value and that value has at least `majority`
of the confident reads in the window. An end-of-limit sign needs the same and clears the limit. The limit then stays
in force until another limit or an end sign is confirmed, or `hold_s` has passed (a limit also ends at the next
intersection, which this does not see).

While a limit is in force, `update` returns a `SpeedSignEvent` every call (edge/alerts says it once, and compares the
speed with it for the over-limit warning); `announced` is set on the call that confirmed it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from edge.alerts.events import SpeedSignEvent
from edge.signs.labels import limit_of


@dataclass(frozen=True)
class LimitConfig:
    n_consistent: int = 3
    window_s: float = 2.0
    min_conf: float = 0.6
    majority: float = 2 / 3
    hold_s: float = 600.0
    cooldown_s: float = 3.0  # after a confirmation, the same sign passing by is not confirmed again


@dataclass(frozen=True)
class SignDecision:
    t: float
    in_force: int | None
    announced: int | None = None  # limit confirmed on this call
    ended: bool = False  # an end-of-limit sign confirmed on this call
    candidate: str | None = None  # leading value in the window (for display)
    event: SpeedSignEvent | None = None
    votes: dict[str, int] = field(default_factory=dict)


class LimitTracker:
    def __init__(self, config: LimitConfig | None = None) -> None:
        self.c = config or LimitConfig()
        self.reset()

    def reset(self) -> None:
        self._reads: list[tuple[float, str, float]] = []
        self.limit: int | None = None
        self._since: float | None = None
        self._confirmed: tuple[str, float] | None = None
        self._conf = 0.0

    def update(self, t: float, reads: list[tuple[str, float]], speed_kmh: float | None = None) -> SignDecision:
        """reads: (reader class, probability) of every sign read in this frame; "other" reads are ignored."""
        c = self.c
        for name, p in reads:
            if name != "other" and p >= c.min_conf:
                self._reads.append((t, name, p))
        self._reads = [r for r in self._reads if t - r[0] <= c.window_s]
        if self.limit is not None and self._since is not None and t - self._since > c.hold_s:
            self.limit, self._since = None, None

        votes: dict[str, int] = {}
        for _, name, _ in self._reads:
            votes[name] = votes.get(name, 0) + 1
        total = sum(votes.values())
        lead = max(votes, key=lambda k: votes[k]) if votes else None
        announced, ended = None, False
        if lead is not None and votes[lead] >= c.n_consistent and votes[lead] >= c.majority * total:
            recent = self._confirmed is not None and self._confirmed[0] == lead and t - self._confirmed[1] < c.cooldown_s
            if not recent:
                value = limit_of(lead)
                probs = [p for _, n, p in self._reads if n == lead]
                if lead == "end":
                    if self.limit is not None:
                        ended = True
                    self.limit, self._since = None, None
                elif value != self.limit:
                    self.limit, self._since, announced = value, t, value
                    self._conf = sum(probs) / len(probs)
                else:
                    self._since = t  # the same limit again: it is still in force
                self._confirmed = (lead, t)
        event = None
        if self.limit is not None:
            event = SpeedSignEvent(t=t, confidence=round(self._conf, 3), limit_kmh=self.limit, speed_kmh=speed_kmh)
        return SignDecision(t, self.limit, announced, ended, lead, event, votes)
