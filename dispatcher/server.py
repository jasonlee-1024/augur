"""Dispatcher HTTP server (system_design.md, Server - Scheduler).

    POST /v1/chat/completions   OpenAI chat body plus "SessionId"; proxied to the
                                session's model router, streamed when "stream" is true
    POST /session/arrive        {"SessionId", "arrival" (epoch s, optional), "repo" (optional)}:
                                register a session before its first request (priority runs)
    POST /session/finish        {"SessionId": ...}
    GET  /sessions              active session list and current load, for inspection

Run:
    uv run python -m dispatcher.server \\
        --big-url http://big-router:30000 --small-url http://small-router:30000 \\
        --big-capacity 24 --small-capacity 40                     # random policy
    uv run python -m dispatcher.server ... --policy difficulty_aware \\
        --predictor-url http://clef:30000 --q-ref-ms 10000
    uv run python -m dispatcher.server ... --policy handoff --handoff-frac 0.35 \\
        --handoff-by difficulty --predictor-url http://clef:30000   # big first, then small
    uv run python -m dispatcher.server --policy single --big-url http://engine:31000 \
        --big-capacity 24 --priority remaining_age --priority-w 0.5 \
        --predictor-url http://clef:30000                  # one model, session priorities
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import random
import time
from typing import Protocol

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from dispatcher import priority as prio
from dispatcher.config import (
    BIG,
    DIFFICULTY_AWARE,
    HANDOFF,
    HANDOFF_DIFFICULTY,
    HANDOFF_MEAN,
    POLICIES,
    PRIO_NONE,
    PRIORITY_MODES,
    RANDOM,
    SINGLE,
    SMALL,
    Config,
    DispatchParams,
    ModelEndpoint,
    PriorityParams,
)
from dispatcher.load import PrefillQueueMonitor
from dispatcher.policies import Decision, Load, choose_model, choose_random, handoff_step
from dispatcher.sessions import Session, SessionTable
from predictor.difficulty_predictor import ClefPredictor, extract_issue
from predictor.progress_predictor import ClefProgress, state_from_messages

log = logging.getLogger("dispatcher")

SESSION_FIELD = "SessionId"
# Hop-by-hop or recomputed by the server; never copied from the upstream response.
_DROP_HEADERS = {"content-length", "transfer-encoding", "connection", "content-encoding"}


class Predictor(Protocol):
    async def score(self, issue: str, repo: str | None = None) -> float | None: ...


class Progress(Protocol):
    async def progress(self, state: dict) -> float | None: ...


def create_app(cfg: Config, predictor: Predictor | None = None,
               transport: httpx.AsyncBaseTransport | None = None,
               progress: Progress | None = None,
               clock=time.time) -> FastAPI:
    """predictor, progress, transport and clock are injectable for tests; by default Clef,
    the network and wall time."""
    sessions = SessionTable(cfg.idle_timeout_s, clock=clock)
    endpoints = cfg.endpoints
    rng = random.Random(cfg.seed)
    pp: PriorityParams = cfg.priority
    epoch = clock()
    needs_difficulty = cfg.policy in (DIFFICULTY_AWARE, HANDOFF) or pp.uses_clef
    background: set[asyncio.Task] = set()  # in-flight Q2 requests (kept so they are not GC'd)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal predictor, progress
        http = httpx.AsyncClient(transport=transport, timeout=cfg.upstream_timeout_s)
        if predictor is None and needs_difficulty:
            predictor = ClefPredictor(url=cfg.predictor_url, model=cfg.predictor_model,
                                      timeout_s=cfg.predictor_timeout_s, http=http)
        if progress is None and pp.uses_clef:
            progress = ClefProgress(url=cfg.predictor_url, model=cfg.predictor_model,
                                    timeout_s=pp.q2_timeout_s, http=http)
        monitor = PrefillQueueMonitor(endpoints, http, cfg.ewma_alpha, cfg.poll_interval_s)
        # The single policy talks to the engine directly (no router, no /load/prefill_queue).
        poller = None if cfg.policy == SINGLE else asyncio.create_task(monitor.run())
        app.state.http, app.state.monitor = http, monitor
        try:
            yield
        finally:
            for task in [poller, *background]:
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            await http.aclose()

    app = FastAPI(title="augur-dispatcher", lifespan=lifespan)
    app.state.sessions = sessions
    app.state.background = background

    def log_priority(row: dict) -> None:
        if cfg.priority_log:
            with open(cfg.priority_log, "a") as f:
                f.write(json.dumps({"t": clock()} | row) + "\n")

    def current_load(monitor: PrefillQueueMonitor) -> dict[str, Load]:
        return {name: Load(agent=sessions.active_sessions(name) / ep.capacity,
                           queue=monitor.queue_ms(name) / cfg.params.q_ref_ms)
                for name, ep in endpoints.items()}

    def log_decision(session: Session, decision: Decision, load: dict[str, Load],
                     active: dict[str, int], **extra) -> None:
        log.info("session %s -> %s (%s)", session.session_id, decision.model, decision.reason)
        if cfg.decision_log:
            with open(cfg.decision_log, "a") as f:
                f.write(json.dumps({
                    "t": time.time(), "session_id": session.session_id, "model": decision.model,
                    "difficulty": session.difficulty, "score": decision.score,
                    "reason": decision.reason,
                    "load": {name: {"active_sessions": active[name], "A": l.agent, "Q": l.queue}
                             for name, l in load.items()},
                } | extra) + "\n")

    async def assign_model(session: Session, body: dict, monitor: PrefillQueueMonitor) -> None:
        """Flow step 4: once per session, on its first request."""
        decision: Decision
        load = current_load(monitor)
        active = {name: sessions.active_sessions(name) for name in endpoints}
        extra = {}
        difficulty = None
        if needs_difficulty:
            difficulty = await predictor.score(extract_issue(body.get("messages") or []),
                                               session.repo)
            session.difficulty = difficulty
        if pp.uses_clef:  # first estimate: no progress yet, counted from arrival
            d = difficulty if difficulty is not None else pp.difficulty_fallback
            session.remaining_est = prio.estimate(d, 0.0, pp)
            session.est_time, session.est_step = session.arrival_time, 0
            session.q2 = 0.0
        if cfg.policy == RANDOM:
            decision = choose_random(rng)
        elif cfg.policy == SINGLE:
            decision = Decision(BIG, "single", None)
        else:
            if cfg.policy == HANDOFF:
                session.handoff_step = handoff_step(difficulty, cfg.params)
                decision = Decision(BIG, f"handoff after step {session.handoff_step}", None)
                extra = {"handoff_step": session.handoff_step}
            else:
                decision = choose_model(difficulty, load, cfg.params)
        session.model = decision.model
        log_decision(session, decision, load, active, **extra)

    def maybe_hand_off(session: Session, monitor: PrefillQueueMonitor) -> None:
        """handoff policy: once the session has run its steps on BIG, move it to SMALL for good."""
        if (session.handoff_step is None or session.model != BIG
                or session.current_step <= session.handoff_step):
            return
        load = current_load(monitor)
        active = {name: sessions.active_sessions(name) for name in endpoints}
        session.model = SMALL
        log_decision(session, Decision(SMALL, f"handoff at step {session.current_step}", None),
                     load, active, event="handoff", step=session.current_step)

    def maybe_refresh_q2(session: Session, body: dict) -> None:
        """At the start of step q2_every x n + 1, ask Clef for progress in the background;
        the step goes on at once and later steps use the new estimate."""
        done = session.current_step - 1
        if (not pp.uses_clef or session.q2_pending or done <= 0 or done % pp.q2_every
                or session.q2_step == done):
            return
        state, k = state_from_messages(session.repo or "", body.get("messages") or [])
        sent = clock()
        session.q2_pending = True

        async def ask() -> None:
            try:
                score = await progress.progress(state)
            finally:
                session.q2_pending = False
            if score is None or sessions.get(session.session_id) is not session:
                log_priority({"event": "q2_failed" if score is None else "q2_late",
                              "session_id": session.session_id, "step": done})
                return
            d = session.difficulty if session.difficulty is not None else pp.difficulty_fallback
            session.q2, session.q2_step = prio.q2_fraction(score), done
            session.remaining_est, session.est_time = prio.estimate(d, session.q2, pp), sent
            session.est_step = done
            log_priority({"event": "q2", "session_id": session.session_id, "step": done,
                          "k": k, "score": score, "q2": session.q2, "difficulty": d,
                          "remaining_est": session.remaining_est, "sent": sent,
                          "latency_s": clock() - sent})

        task = asyncio.create_task(ask())
        background.add(task)
        task.add_done_callback(background.discard)

    def stamp_priority(session: Session, body: dict) -> None:
        now, done = clock(), session.current_step - 1
        value = prio.priority(pp.mode, now, session.arrival_time, session.remaining_est,
                              session.est_time, pp, epoch, done=done, k_u=session.est_step)
        if value is None:
            return
        body["priority"] = value
        session.priority = value
        if session.remaining_est is None:
            rem = None
        elif pp.by_steps:  # in steps
            rem = prio.remaining_steps(session.remaining_est, session.est_step, done)
        else:  # in seconds
            rem = prio.remaining(session.remaining_est, session.est_time, now)
        log_priority({"event": "request", "session_id": session.session_id,
                      "step": session.current_step, "priority": value, "remaining": rem,
                      "est_step": session.est_step, "age": now - session.arrival_time})

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        session_id = body.pop(SESSION_FIELD, None)
        if not session_id:
            raise HTTPException(400, f"missing {SESSION_FIELD} in the request body")
        session_id = str(session_id)

        session = sessions.begin_request(session_id)  # steps 1-3
        http: httpx.AsyncClient = request.app.state.http
        try:
            if session.model is None:  # a retried first request also lands here
                await assign_model(session, body, request.app.state.monitor)
            maybe_hand_off(session, request.app.state.monitor)
            maybe_refresh_q2(session, body)
            stamp_priority(session, body)
            ep = endpoints[session.model]
            if ep.served_model:
                body["model"] = ep.served_model
            upstream = http.build_request("POST", f"{ep.url}/v1/chat/completions", json=body)
            resp = await http.send(upstream, stream=True)  # step 5
        except Exception as e:
            sessions.end_llm(session_id)  # step 7 on failure
            log.warning("session %s: upstream request failed: %s", session_id, e)
            raise HTTPException(502, f"upstream request failed: {e}") from e

        headers = {k: v for k, v in resp.headers.items() if k.lower() not in _DROP_HEADERS}

        async def relay():  # step 6
            try:
                async for chunk in resp.aiter_raw():
                    yield chunk
            finally:
                await resp.aclose()
                sessions.end_llm(session_id)  # step 7, success or failure

        return StreamingResponse(relay(), status_code=resp.status_code, headers=headers)

    @app.post("/session/arrive")
    async def session_arrive(request: Request):
        body = await request.json()
        session_id = body.get(SESSION_FIELD)
        if not session_id:
            raise HTTPException(400, f"missing {SESSION_FIELD} in the request body")
        arrival = body.get("arrival")
        s = sessions.arrive(str(session_id), None if arrival is None else float(arrival),
                            body.get("repo"))
        return {"session_id": s.session_id, "arrival": s.arrival_time}

    @app.post("/session/finish")
    async def session_finish(request: Request):
        body = await request.json()
        session_id = body.get(SESSION_FIELD)
        if not session_id:
            raise HTTPException(400, f"missing {SESSION_FIELD} in the request body")
        removed, expired = sessions.finish(str(session_id))
        if expired:
            log.info("removed %d idle sessions: %s", len(expired), expired)
        return {"removed": removed, "expired": expired, "active_sessions": len(sessions)}

    @app.get("/sessions")
    async def list_sessions(request: Request):
        load = current_load(request.app.state.monitor)
        return JSONResponse({
            "sessions": sessions.snapshot(),
            "load": {name: {"active_sessions": sessions.active_sessions(name),
                            "A": l.agent, "Q": l.queue,
                            "prefill_queue_ms_ewma": request.app.state.monitor.ewma_ms[name]}
                     for name, l in load.items()},
        })

    return app


def parse_args(argv: list[str] | None = None) -> tuple[Config, str, int]:
    ap = argparse.ArgumentParser(description="Augur session dispatcher")
    for name in (BIG, SMALL):
        ap.add_argument(f"--{name}-url", required=name == BIG,
                        help=f"{name} model's sgl-router base URL (single policy: the engine; "
                             f"no --small-url)")
        ap.add_argument(f"--{name}-model", default=None,
                        help=f"model name sent to the {name} router (default: keep the client's)")
        ap.add_argument(f"--{name}-capacity", type=int, required=name == BIG,
                        help=f"capacity_m of the {name} model (max concurrent sessions)")
    ap.add_argument("--policy", choices=POLICIES, default=RANDOM,
                    help="random: either model with equal probability; difficulty_aware: "
                         "Clef difficulty bands plus load; handoff: big model first, small "
                         "model after a number of steps")
    ap.add_argument("--handoff-frac", type=float, default=DispatchParams.handoff_frac,
                    help="handoff: steps on the big model = round(frac x expected steps)")
    ap.add_argument("--handoff-by", choices=(HANDOFF_MEAN, HANDOFF_DIFFICULTY),
                    default=DispatchParams.handoff_by,
                    help="handoff: expected steps from the overall mean (same switch step for "
                         "every session) or from the session's Clef quartile")
    ap.add_argument("--priority", choices=PRIORITY_MODES, default=PRIO_NONE,
                    help="request priority sent to SGLang (lower first): none, fcfs (session "
                         "arrival), remaining (predicted remaining seconds), remaining_age "
                         "(remaining - w x age), remaining_steps (predicted remaining steps, "
                         "counted down per step); see docs/priority_management.md")
    ap.add_argument("--priority-a", type=float, default=PriorityParams.a_s,
                    help="remaining, remaining_age: seconds per unit of Difficulty x (1 - Q2)")
    ap.add_argument("--priority-b", type=float, default=PriorityParams.b_steps,
                    help="remaining_steps: steps per unit of Difficulty x (1 - Q2)")
    ap.add_argument("--priority-w", type=float, default=PriorityParams.w,
                    help="remaining_age: weight of age (seconds per second)")
    ap.add_argument("--q2-every", type=int, default=PriorityParams.q2_every,
                    help="refresh progress (Q2) every this many steps")
    ap.add_argument("--priority-log", default=None,
                    help="append one JSON line per priority sent and per Q2 answer")
    ap.add_argument("--seed", type=int, default=None, help="random policy seed")
    ap.add_argument("--q-ref-ms", type=float, default=None,
                    help="Q_ref: normalizer for the prefill queue time, e.g. its p90; "
                         "required by --policy difficulty_aware")
    ap.add_argument("--hi", type=float, default=DispatchParams.hi,
                    help="Clef raw score (0-3) at or above which a session goes to the big model")
    ap.add_argument("--lo", type=float, default=DispatchParams.lo,
                    help="Clef raw score (0-3) at or below which a session goes to the small model")
    ap.add_argument("--w-a", type=float, default=DispatchParams.w_a, help="weight of agent load")
    ap.add_argument("--w-q", type=float, default=DispatchParams.w_q,
                    help="weight of real-time (prefill queue) load")
    ap.add_argument("--ewma-alpha", type=float, default=0.3)
    ap.add_argument("--poll-interval-s", type=float, default=1.0)
    ap.add_argument("--idle-timeout-s", type=float, default=600.0)
    ap.add_argument("--predictor-url", default=None,
                    help="Clef SGLang server base URL (serves /v1/systemone); "
                         "required by --policy difficulty_aware")
    ap.add_argument("--predictor-model", default="Cloudflare/clef")
    ap.add_argument("--predictor-timeout-s", type=float, default=10.0)
    ap.add_argument("--decision-log", default=None,
                    help="append one JSON line per model assignment to this file")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    if a.policy != SINGLE and (not a.small_url or a.small_capacity is None):
        ap.error(f"--policy {a.policy} needs --small-url and --small-capacity")
    if PriorityParams(mode=a.priority).uses_clef and not a.predictor_url:
        ap.error(f"--priority {a.priority} needs --predictor-url")
    if a.q2_every <= 0 or a.priority_a <= 0 or a.priority_b <= 0 or a.priority_w < 0:
        ap.error("--q2-every, --priority-a and --priority-b must be positive, "
                 "--priority-w >= 0")
    if not 0 <= a.lo < a.hi <= 3:
        ap.error("need 0 <= lo < hi <= 3 (Clef raw score)")
    if a.policy == DIFFICULTY_AWARE and (not a.predictor_url or a.q_ref_ms is None):
        ap.error("--policy difficulty_aware needs --predictor-url and --q-ref-ms")
    if a.policy == HANDOFF and not a.predictor_url:
        ap.error("--policy handoff needs --predictor-url")
    if not 0 < a.handoff_frac <= 1:
        ap.error("--handoff-frac must be in (0, 1]")
    if a.w_a < 0 or a.w_q < 0:
        ap.error("--w-a and --w-q must be >= 0")
    if a.big_capacity <= 0 or (a.small_capacity is not None and a.small_capacity <= 0) or (
            a.q_ref_ms is not None and a.q_ref_ms <= 0):
        ap.error("capacities and --q-ref-ms must be positive")

    def endpoint(name: str) -> ModelEndpoint:
        return ModelEndpoint(name=name, url=getattr(a, f"{name}_url").rstrip("/"),
                             served_model=getattr(a, f"{name}_model"),
                             capacity=getattr(a, f"{name}_capacity"))

    cfg = Config(big=endpoint(BIG), small=None if a.policy == SINGLE else endpoint(SMALL),
                 params=DispatchParams(hi=a.hi, lo=a.lo, w_a=a.w_a, w_q=a.w_q,
                                       q_ref_ms=a.q_ref_ms or DispatchParams.q_ref_ms,
                                       handoff_frac=a.handoff_frac, handoff_by=a.handoff_by),
                 policy=a.policy, seed=a.seed,
                 ewma_alpha=a.ewma_alpha, poll_interval_s=a.poll_interval_s,
                 idle_timeout_s=a.idle_timeout_s, predictor_url=a.predictor_url,
                 predictor_model=a.predictor_model,
                 predictor_timeout_s=a.predictor_timeout_s, decision_log=a.decision_log,
                 priority=PriorityParams(mode=a.priority, a_s=a.priority_a,
                                         b_steps=a.priority_b, w=a.priority_w,
                                         q2_every=a.q2_every),
                 priority_log=a.priority_log)
    return cfg, a.host, a.port


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg, host, port = parse_args()
    uvicorn.run(create_app(cfg), host=host, port=port)


if __name__ == "__main__":
    main()
