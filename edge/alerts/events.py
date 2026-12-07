"""Perception events in, alert vocabulary out. Pure data: no behaviour that could act on the vehicle."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum


class Severity(IntEnum):
    ADVISORY = 1
    WARNING = 2
    DANGER = 3


class AlertKind(StrEnum):
    """The only alert kinds that exist. Declared in priority order, most urgent first."""

    COLLISION = "collision"
    TOO_CLOSE = "too_close"
    LANE_DEPARTURE = "lane_departure"
    OVER_LIMIT = "over_limit"
    SIGN_INFO = "sign_info"

    @property
    def rank(self) -> int:
        """0 is the most urgent. The order collision > too close > lane departure > over limit > sign is fixed."""
        return list(AlertKind).index(self)


OBJECT_CLASSES = ("car", "motorbike", "pedestrian", "truck", "bus")
BEARINGS = ("left", "ahead", "right")
SIDES = ("left", "right")


@dataclass(frozen=True)
class FcwEvent:
    """Forward collision: `risk` (0..1) from a learned model and/or `ttc_s` from the box-growth estimator."""

    t: float
    confidence: float
    risk: float | None = None
    ttc_s: float | None = None
    object_class: str = "car"
    bearing: str = "ahead"


@dataclass(frozen=True)
class LdwEvent:
    """Lane departure toward `side`; `offset_m` is how far the vehicle has moved from the lane centre that way."""

    t: float
    confidence: float
    side: str
    offset_m: float
    indicator_on: bool = False
    indicator_unknown: bool = False


@dataclass(frozen=True)
class SpeedSignEvent:
    """A speed-limit sign in force. `speed_kmh` is the vehicle's current speed when known."""

    t: float
    confidence: float
    limit_kmh: int
    speed_kmh: float | None = None


@dataclass(frozen=True)
class FollowingEvent:
    """Gap to the vehicle ahead. `required_gap_m` defaults to the Thông tư 38/2024 value for `speed_kmh`."""

    t: float
    confidence: float
    gap_m: float
    speed_kmh: float
    required_gap_m: float | None = None


Event = FcwEvent | LdwEvent | SpeedSignEvent | FollowingEvent


class SafeGap:
    """Minimum gap to the vehicle ahead, Thông tư 38/2024/TT-BGTVT Article 11 (same table as the iOS and Android apps).

    60 km/h and up to 60: 35 m; up to 80: 55 m; up to 100: 70 m; up to 120: 100 m.
    Below 60 km/h the rule sets no number, so no gap is required.
    """

    TABLE = ((60.0, 35.0), (80.0, 55.0), (100.0, 70.0))
    TOP = 100.0
    MINIMUM_SPEED = 60.0

    @classmethod
    def meters(cls, speed_kmh: float) -> float | None:
        if speed_kmh != speed_kmh or speed_kmh in (float("inf"), float("-inf")) or speed_kmh < cls.MINIMUM_SPEED:
            return None
        for upper, metres in cls.TABLE:
            if speed_kmh <= upper:
                return metres
        return cls.TOP
