"""Session priority (docs/priority_management.md, Algorithm Design). Pure functions.

v1, in seconds: remaining(t) = R_u - (t - t_u), R_u = a x Difficulty x (1 - Q2) estimated at
time t_u (the session's arrival before its first Q2 answer, then the time each Q2 request was
sent). It counts down with wall time and may go negative.

v2, in steps: remaining_steps(k) = R_u - (k - k_u), R_u = b x Difficulty x (1 - Q2) estimated
when k_u steps were done (0 at arrival, then the steps done when each Q2 request was sent),
k = steps done now. It counts down one per step, whatever the engine's speed.

    fcfs             priority = arrival time (seconds since the dispatcher started)
    remaining        priority = remaining(t)
    remaining_age    priority = remaining(t) - w x (t - arrival)
    remaining_steps  priority = remaining_steps(k)

Lower runs first. SGLang takes an integer, so values are rounded (to whole seconds or steps).
"""

from __future__ import annotations

from dispatcher.config import (
    PRIO_FCFS,
    PRIO_NONE,
    PRIO_REMAINING,
    PRIO_REMAINING_AGE,
    PRIO_REMAINING_STEPS,
    PriorityParams,
)


def q2_fraction(score: float) -> float:
    """Clef progress score (expected level 0-3) -> 0-1."""
    return min(1.0, max(0.0, score / 3))


def estimate(difficulty: float, q2: float, p: PriorityParams) -> float:
    """Predicted remaining work at the moment of the estimate: steps for remaining_steps,
    else seconds."""
    return (p.b_steps if p.by_steps else p.a_s) * difficulty * (1 - q2)


def remaining(r_u: float, t_u: float, now: float) -> float:
    return r_u - (now - t_u)


def remaining_steps(r_u: float, k_u: int, done: int) -> float:
    return r_u - (done - k_u)


def priority(mode: str, now: float, arrival: float, r_u: float | None, t_u: float | None,
             p: PriorityParams, epoch: float, done: int = 0, k_u: int = 0) -> int | None:
    """None: send no priority (mode none). epoch: the dispatcher's start, so values stay small.
    done / k_u: steps done now / when R_u was estimated (remaining_steps only)."""
    if mode == PRIO_NONE:
        return None
    if mode == PRIO_FCFS:
        return round(arrival - epoch)
    if r_u is None:
        raise ValueError(f"priority mode {mode} needs an estimate")
    if mode == PRIO_REMAINING_STEPS:
        return round(remaining_steps(r_u, k_u, done))
    if t_u is None:
        raise ValueError(f"priority mode {mode} needs an estimate time")
    rem = remaining(r_u, t_u, now)
    if mode == PRIO_REMAINING:
        return round(rem)
    if mode == PRIO_REMAINING_AGE:
        return round(rem - p.w * (now - arrival))
    raise ValueError(f"unknown priority mode {mode}")
