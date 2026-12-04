"""Pure-Python FSRS-5 spaced-repetition scheduler for surgical recall cards."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import math
from typing import Literal

FSRSStateName = Literal["new", "learning", "review", "relearning"]
FSRSRating = Literal[1, 2, 3, 4]

# FSRS-5 default parameters (19 weights)
DEFAULT_W = (
    0.40255,
    1.18385,
    3.173,
    15.69105,
    7.1949,
    0.5345,
    1.4604,
    0.0046,
    1.54575,
    0.1192,
    1.01925,
    1.9395,
    0.11,
    0.29605,
    2.2698,
    0.2315,
    2.9898,
    0.51655,
    0.6621,
)

REQUEST_RETENTION = 0.90
MAX_INTERVAL_DAYS = 365
_FACTOR = 19.0 / 81.0
_DECAY = -0.5


@dataclass
class FSRSCardState:
    """Serialized memory state stored in recall_cards.fsrs_state_json."""

    state: FSRSStateName = "new"
    stability: float = 0.0
    difficulty: float = 0.0
    elapsed_days: int = 0
    scheduled_days: int = 0
    reps: int = 0
    lapses: int = 0
    last_review: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str | None) -> "FSRSCardState":
        if not raw:
            return cls()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return cls()
        return cls(
            state=data.get("state", "new"),
            stability=float(data.get("stability", 0.0)),
            difficulty=float(data.get("difficulty", 0.0)),
            elapsed_days=int(data.get("elapsed_days", 0)),
            scheduled_days=int(data.get("scheduled_days", 0)),
            reps=int(data.get("reps", 0)),
            lapses=int(data.get("lapses", 0)),
            last_review=data.get("last_review"),
        )


@dataclass
class ScheduledOutcome:
    """Result of rating one card in FSRS."""

    next_state: FSRSCardState
    due_at: datetime
    interval_label: str


def new_card_state_json() -> str:
    """Return initial JSON string for a brand-new recall card."""
    return FSRSCardState().to_json()


def _clamp_d(value: float) -> float:
    return max(1.0, min(10.0, value))


def _clamp_s(value: float) -> float:
    return max(0.1, min(float(MAX_INTERVAL_DAYS), value))


def _init_difficulty(rating: int) -> float:
    return _clamp_d(DEFAULT_W[4] - math.exp(DEFAULT_W[5] * (rating - 1)) + 1.0)


def _init_stability(rating: int) -> float:
    return max(0.1, DEFAULT_W[rating - 1])


def _retrievability(elapsed_days: float, stability: float) -> float:
    if stability <= 0.0:
        return 0.0
    return (1.0 + _FACTOR * (max(0.0, elapsed_days) / stability)) ** _DECAY


def _next_interval_days(stability: float) -> int:
    raw = (stability / _FACTOR) * (REQUEST_RETENTION ** (1.0 / _DECAY) - 1.0)
    return max(1, min(MAX_INTERVAL_DAYS, int(round(raw))))


def _next_difficulty(d: float, rating: int) -> float:
    d0_easy = _init_difficulty(4)
    delta = -DEFAULT_W[6] * (rating - 3)
    damped = d + delta * (10.0 - d) / 9.0
    mean_reverted = DEFAULT_W[7] * d0_easy + (1.0 - DEFAULT_W[7]) * damped
    return _clamp_d(mean_reverted)


def _next_recall_stability(d: float, s: float, r: float, rating: int) -> float:
    hard_penalty = DEFAULT_W[15] if rating == 2 else 1.0
    easy_bonus = DEFAULT_W[16] if rating == 4 else 1.0
    growth = (
        math.exp(DEFAULT_W[8])
        * (11.0 - d)
        * (s ** (-DEFAULT_W[9]))
        * (math.exp((1.0 - r) * DEFAULT_W[10]) - 1.0)
        * hard_penalty
        * easy_bonus
        + 1.0
    )
    return _clamp_s(s * growth)


def _next_short_term_stability(s: float, rating: int) -> float:
    return _clamp_s(s * math.exp(DEFAULT_W[17] * (rating - 3 + DEFAULT_W[18])))


def _next_forget_stability(d: float, s: float, r: float) -> float:
    new_s = (
        DEFAULT_W[11]
        * (d ** (-DEFAULT_W[12]))
        * (((s + 1.0) ** DEFAULT_W[13]) - 1.0)
        * math.exp((1.0 - r) * DEFAULT_W[14])
    )
    short_term_cap = _clamp_s(s / math.exp(DEFAULT_W[17] * DEFAULT_W[18]))
    return _clamp_s(min(s, short_term_cap, new_s))


def format_interval_label(delta: timedelta) -> str:
    """Format a review timedelta compactly for mobile FSRS rating buttons."""
    total_minutes = max(1, int(round(delta.total_seconds() / 60.0)))
    if total_minutes < 60:
        return f"{total_minutes}m"
    total_hours = total_minutes / 60.0
    if total_hours < 24:
        return f"{int(round(total_hours))}h"
    days = max(1, int(round(delta.total_seconds() / 86400.0)))
    if days >= 30:
        months = round(days / 30.0, 1)
        return f"{int(months)}mo" if months.is_integer() else f"{months}mo"
    return f"{days}d"


def schedule_review(
    state_json: str | None,
    rating: int,
    now: datetime | None = None,
) -> ScheduledOutcome:
    """Compute the updated FSRS state, next due datetime, and display label for a rating (1..4)."""
    if rating not in (1, 2, 3, 4):
        raise ValueError(f"FSRS rating must be 1, 2, 3, or 4 (got {rating}).")

    ts = now or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)

    prev = FSRSCardState.from_json(state_json)
    elapsed_days = 0
    elapsed_days_exact = 0.0
    if prev.last_review:
        try:
            prev_dt = datetime.fromisoformat(prev.last_review)
            if prev_dt.tzinfo is None:
                prev_dt = prev_dt.replace(tzinfo=timezone.utc)
            elapsed_seconds = max(0.0, (ts - prev_dt).total_seconds())
            elapsed_days_exact = elapsed_seconds / 86400.0
            elapsed_days = int(elapsed_days_exact)
        except ValueError:
            elapsed_days = 0
            elapsed_days_exact = 0.0

    reps = prev.reps + 1
    lapses = prev.lapses

    if prev.state == "new":
        s = _init_stability(rating)
        d = _init_difficulty(rating)
        if rating == 1:
            due_delta = timedelta(minutes=5)
            next_state_name: FSRSStateName = "learning"
            sched_days = 0
        elif rating == 2:
            due_delta = timedelta(minutes=10)
            next_state_name = "learning"
            sched_days = 0
        elif rating == 3:
            sched_days = max(1, _next_interval_days(s))
            due_delta = timedelta(days=sched_days)
            next_state_name = "review"
        else:
            sched_days = max(4, _next_interval_days(s))
            due_delta = timedelta(days=sched_days)
            next_state_name = "review"
    elif prev.state in ("learning", "relearning"):
        d = _next_difficulty(prev.difficulty or _init_difficulty(3), rating)
        base_s = max(0.2, prev.stability or _init_stability(rating))
        s = _next_short_term_stability(base_s, rating)
        if rating == 1:
            if prev.state == "relearning":
                lapses = prev.lapses
            due_delta = timedelta(minutes=5)
            next_state_name = prev.state
            sched_days = 0
        elif rating == 2:
            due_delta = timedelta(minutes=10)
            next_state_name = prev.state
            sched_days = 0
        elif rating == 3:
            sched_days = max(1, _next_interval_days(s))
            due_delta = timedelta(days=sched_days)
            next_state_name = "review"
        else:
            good_s = _next_short_term_stability(base_s, 3)
            good_days = max(1, _next_interval_days(good_s))
            sched_days = max(2, good_days + 1, _next_interval_days(s))
            due_delta = timedelta(days=sched_days)
            next_state_name = "review"
    else:
        # Standard memory-review card: use continuous elapsed_days_exact so <24h reviews grow stability
        r = _retrievability(elapsed_days_exact, prev.stability)
        d = _next_difficulty(prev.difficulty, rating)
        if rating == 1:
            lapses = prev.lapses + 1
            s = _next_forget_stability(d, prev.stability, r)
            due_delta = timedelta(minutes=10)
            next_state_name = "relearning"
            sched_days = 0
        else:
            s = _next_recall_stability(d, prev.stability, r, rating)
            base_days = _next_interval_days(s)
            if rating == 2:
                sched_days = max(1, base_days)
            elif rating == 3:
                hard_s = _next_recall_stability(d, prev.stability, r, 2)
                hard_days = max(1, _next_interval_days(hard_s))
                sched_days = max(hard_days + 1 if base_days <= hard_days and prev.stability > 1.5 else hard_days, base_days)
            else:
                good_s = _next_recall_stability(d, prev.stability, r, 3)
                good_days = max(1, _next_interval_days(good_s))
                sched_days = max(good_days + 1, base_days)
            sched_days = min(MAX_INTERVAL_DAYS, sched_days)
            due_delta = timedelta(days=sched_days)
            next_state_name = "review"

    due_at = ts + due_delta
    next_state = FSRSCardState(
        state=next_state_name,
        stability=round(s, 4),
        difficulty=round(d, 4),
        elapsed_days=elapsed_days,
        scheduled_days=sched_days,
        reps=reps,
        lapses=lapses,
        last_review=ts.isoformat(),
    )
    return ScheduledOutcome(
        next_state=next_state,
        due_at=due_at,
        interval_label=format_interval_label(due_delta),
    )


def preview_intervals(state_json: str | None, now: datetime | None = None) -> dict[str, str]:
    """Return human-readable next intervals keyed by string rating '1'..'4'."""
    ts = now or datetime.now(timezone.utc)
    return {
        str(r): schedule_review(state_json, r, now=ts).interval_label
        for r in (1, 2, 3, 4)
    }
