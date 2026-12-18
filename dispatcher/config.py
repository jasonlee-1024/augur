"""Dispatcher configuration, set at startup (see system_design.md)."""

from __future__ import annotations

from dataclasses import dataclass

BIG, SMALL = "big", "small"
RANDOM, DIFFICULTY_AWARE, HANDOFF, SINGLE = "random", "difficulty_aware", "handoff", "single"
POLICIES = (RANDOM, DIFFICULTY_AWARE, HANDOFF, SINGLE)  # single: every session on BIG, no SMALL
# Request priority (docs/priority_management.md). Lower value is served first by SGLang
# (--schedule-low-priority-values-first); every request of a session carries the session's value.
PRIO_NONE, PRIO_FCFS, PRIO_REMAINING, PRIO_REMAINING_AGE, PRIO_REMAINING_STEPS = (
    "none", "fcfs", "remaining", "remaining_age", "remaining_steps")
PRIORITY_MODES = (PRIO_NONE, PRIO_FCFS, PRIO_REMAINING, PRIO_REMAINING_AGE, PRIO_REMAINING_STEPS)
HANDOFF_MEAN, HANDOFF_DIFFICULTY = "mean", "difficulty"  # how handoff predicts a session's steps

# Expected steps of a Qwen3.5-27B session (mini-swe-agent, step limit 200): pass-rate run
# pass-20261205, 300 Codex-trace tasks x 10 runs. Overall mean, and the mean per Clef quartile
# (raw score cut at STEP_LEVEL_CUTS). Recompute when the model, agent, or Clef question changes.
STEPS_MEAN = 84.27
STEP_LEVEL_CUTS = (1.138, 1.355, 1.618)
STEPS_BY_LEVEL = (65.93, 80.47, 89.77, 100.92)


@dataclass(frozen=True)
class ModelEndpoint:
    name: str  # BIG or SMALL
    url: str  # sgl-router base URL; serves /v1/chat/completions and /load/prefill_queue
    served_model: str | None  # written into the request's "model" field; None keeps the client's
    capacity: int  # capacity_m: max concurrent sessions


@dataclass(frozen=True)
class DispatchParams:
    # Thresholds on Clef's raw score (expected level, 0-3). Defaults are the 80th
    # and 20th percentiles of Clef 27B's scores on the 500 SWE-bench Verified tasks
    # with state {repo, issue} (predictor/eval/results/difficulty/clef/answers_clef_27b.jsonl);
    # recompute when the model, state, or question changes.
    hi: float = 1.700
    lo: float = 1.068
    w_a: float = 1.0  # weight of agent load
    w_q: float = 1.0  # weight of real-time (prefill queue) load
    q_ref_ms: float = 10000.0  # Q_ref, from load_test.md
    # handoff policy: every session starts on BIG and moves to SMALL after
    # round(handoff_frac x expected steps) steps; expected steps by handoff_by.
    handoff_frac: float = 0.35
    handoff_by: str = HANDOFF_MEAN


@dataclass(frozen=True)
class PriorityParams:
    """Predicted remaining work = coefficient x Difficulty x (1 - Q2), Difficulty the raw Clef
    score (0-3), Q2 the progress score / 3 (0-1).
    remaining / remaining_age (v1): a_s seconds per unit, counted down with wall time.
    remaining_steps (v2): b_steps steps per unit, counted down with the session's steps, so
    the ranking does not drift with engine load.
    a_s, b_steps: least-squares fits over the 27B clef_progress run (831 checkpoints at steps
    20/40/60; docs/priority_management.md)."""
    mode: str = PRIO_NONE
    a_s: float = 423.0
    b_steps: float = 61.0
    w: float = 0.0  # remaining_age: priority = remaining - w x age
    q2_every: int = 20  # Q2 refresh at the start of step q2_every x n + 1
    # Used when Clef's difficulty fails: median score of the 300 Codex-trace tasks.
    difficulty_fallback: float = 1.356
    q2_timeout_s: float = 60.0

    @property
    def uses_clef(self) -> bool:
        return self.mode in (PRIO_REMAINING, PRIO_REMAINING_AGE, PRIO_REMAINING_STEPS)

    @property
    def by_steps(self) -> bool:
        return self.mode == PRIO_REMAINING_STEPS


@dataclass(frozen=True)
class Config:
    big: ModelEndpoint
    small: ModelEndpoint | None  # None with the single policy
    params: DispatchParams
    policy: str = RANDOM
    seed: int | None = None  # random policy only
    ewma_alpha: float = 0.3  # weight of the newest prefill-queue sample
    poll_interval_s: float = 1.0
    idle_timeout_s: float = 600.0  # /session/finish drops sessions idle this long
    predictor_url: str | None = None  # Clef's SGLang server; required by difficulty_aware
    predictor_model: str = "Cloudflare/clef"
    predictor_timeout_s: float = 10.0
    upstream_timeout_s: float = 600.0
    decision_log: str | None = None  # JSONL of every model assignment, for offline analysis
    priority: PriorityParams = PriorityParams()
    priority_log: str | None = None  # JSONL: every priority sent and every Q2 update

    @property
    def endpoints(self) -> dict[str, ModelEndpoint]:
        return {BIG: self.big} if self.small is None else {BIG: self.big, SMALL: self.small}
