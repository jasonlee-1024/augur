"""In-memory active session list.

All methods are synchronous and called from one asyncio event loop, so no lock
is needed: no await happens between a read and the write that depends on it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import Enum


class Status(str, Enum):
    LLM = "llm"
    TOOL_CALL = "tool-call"


@dataclass
class Session:
    session_id: str
    status: Status
    current_step: int
    model: str | None  # assigned on the first request; None until then
    start_time: float
    last_active_time: float
    difficulty: float | None = None  # Clef raw score used for the decision, for inspection
    handoff_step: int | None = None  # handoff policy: last step on the big model
    # Priority (dispatcher/priority.py). arrival: set by /session/arrive, else the first request.
    arrival_time: float | None = None
    repo: str | None = None
    remaining_est: float | None = None  # R_u: estimated remaining seconds (steps for
    # remaining_steps) at est_time / est_step
    est_time: float | None = None  # t_u
    est_step: int = 0  # k_u: steps done when the estimate was made (0 at arrival)
    q2: float | None = None  # latest progress, 0-1
    q2_step: int | None = None  # steps done when that Q2 was asked
    q2_pending: bool = False
    priority: int | None = None  # last value sent

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


class SessionTable:
    def __init__(self, idle_timeout_s: float, clock: Callable[[], float] = time.time):
        self._sessions: dict[str, Session] = {}
        self._idle_timeout_s = idle_timeout_s
        self._clock = clock

    def arrive(self, session_id: str, arrival_time: float | None = None,
               repo: str | None = None) -> Session:
        """Register a session before its first request (POST /session/arrive): its arrival
        time, for age and FCFS, and its repo, for Clef's state. A no-op on a known session."""
        now = self._clock()
        s = self._sessions.get(session_id)
        if s is None:
            s = Session(session_id=session_id, status=Status.TOOL_CALL, current_step=0,
                        model=None, start_time=now, last_active_time=now,
                        arrival_time=arrival_time if arrival_time is not None else now,
                        repo=repo)
            self._sessions[session_id] = s
        return s

    def begin_request(self, session_id: str) -> Session:
        """Flow steps 1-3: create if new, mark llm, bump the step."""
        now = self._clock()
        s = self._sessions.get(session_id)
        if s is None:
            s = Session(session_id=session_id, status=Status.LLM, current_step=0, model=None,
                        start_time=now, last_active_time=now, arrival_time=now)
            self._sessions[session_id] = s
        s.status = Status.LLM
        s.last_active_time = now
        s.current_step += 1
        return s

    def end_llm(self, session_id: str) -> None:
        """Flow step 7, on success or failure. The session may already be gone."""
        s = self._sessions.get(session_id)
        if s is not None:
            s.status = Status.TOOL_CALL

    def finish(self, session_id: str) -> tuple[bool, list[str]]:
        """Remove the session, then every session idle longer than the timeout."""
        removed = self._sessions.pop(session_id, None) is not None
        cutoff = self._clock() - self._idle_timeout_s
        expired = [sid for sid, s in self._sessions.items() if s.last_active_time < cutoff]
        for sid in expired:
            del self._sessions[sid]
        return removed, expired

    def active_sessions(self, model: str) -> int:
        return sum(1 for s in self._sessions.values() if s.model == model)

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def __len__(self) -> int:
        return len(self._sessions)

    def snapshot(self) -> list[dict]:
        return [s.to_dict() for s in self._sessions.values()]
