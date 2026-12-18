"""Dispatch policies (system_design.md, Dispatcher > Policies)."""

from __future__ import annotations

import random
from dataclasses import dataclass

from dispatcher.config import (
    BIG,
    HANDOFF_DIFFICULTY,
    SMALL,
    STEP_LEVEL_CUTS,
    STEPS_BY_LEVEL,
    STEPS_MEAN,
    DispatchParams,
)


@dataclass(frozen=True)
class Load:
    agent: float  # A_m = active_sessions_m / capacity_m
    queue: float  # Q_m = EWMA(estimated_prefill_queue_ms_m) / Q_ref


@dataclass(frozen=True)
class Decision:
    model: str
    reason: str
    score: float | None  # load score, set only in the middle band


def clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def choose_random(rng: random.Random) -> Decision:
    """random policy: each session goes to either model with equal probability."""
    return Decision(rng.choice((BIG, SMALL)), "random", None)


def choose_model(difficulty: float | None, load: dict[str, Load],
                 p: DispatchParams) -> Decision:
    """difficulty is Clef's raw score; None (prediction failed) falls to the load band."""
    if difficulty is not None and difficulty >= p.hi:
        return Decision(BIG, f"d={difficulty:.3f} >= hi={p.hi:g}", None)
    if difficulty is not None and difficulty <= p.lo:
        return Decision(SMALL, f"d={difficulty:.3f} <= lo={p.lo:g}", None)
    small, big = load[SMALL], load[BIG]
    score = (p.w_a * clip(small.agent - big.agent)
             + p.w_q * clip(small.queue - big.queue))
    d = "none" if difficulty is None else f"{difficulty:.3f}"
    return Decision(BIG if score > 0 else SMALL, f"d={d}, load score={score:.3f}", score)


def expected_steps(difficulty: float | None, by: str) -> float:
    """by=difficulty: mean steps of the session's Clef quartile; otherwise (or if the
    prediction failed) the overall mean."""
    if by != HANDOFF_DIFFICULTY or difficulty is None:
        return STEPS_MEAN
    return STEPS_BY_LEVEL[sum(difficulty >= c for c in STEP_LEVEL_CUTS)]


def handoff_step(difficulty: float | None, p: DispatchParams) -> int:
    """Steps the session runs on BIG; from the next step on it runs on SMALL."""
    return max(1, int(p.handoff_frac * expected_steps(difficulty, p.handoff_by) + 0.5))
