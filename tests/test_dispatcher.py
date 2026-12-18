import asyncio
import json
import random
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from dispatcher.config import (
    BIG,
    DIFFICULTY_AWARE,
    HANDOFF,
    HANDOFF_DIFFICULTY,
    HANDOFF_MEAN,
    RANDOM,
    SMALL,
    Config,
    DispatchParams,
    ModelEndpoint,
)
from dispatcher.policies import Load, choose_model, choose_random, handoff_step
from dispatcher.server import create_app, parse_args
from dispatcher.sessions import SessionTable, Status
from predictor.difficulty_predictor import QUESTION, ClefPredictor, extract_issue

P = DispatchParams(hi=1.7, lo=1.0, w_q=1.0, q_ref_ms=1000)
HARD, MEDIUM, EASY = 2.5, 1.3, 0.5
IDLE = {BIG: Load(0, 0), SMALL: Load(0, 0)}


# --- choose_model -------------------------------------------------------------

def test_difficulty_bands_ignore_load():
    busy_big = {BIG: Load(1, 1), SMALL: Load(0, 0)}
    assert choose_model(1.7, busy_big, P).model == BIG
    busy_small = {BIG: Load(0, 0), SMALL: Load(1, 1)}
    assert choose_model(1.0, busy_small, P).model == SMALL


def test_middle_band_uses_load_only():
    small_busier = {BIG: Load(0.2, 0.0), SMALL: Load(0.8, 0.0)}
    assert choose_model(MEDIUM, small_busier, P).model == BIG
    big_busier = {BIG: Load(0.8, 0.0), SMALL: Load(0.2, 0.0)}
    assert choose_model(MEDIUM, big_busier, P).model == SMALL
    assert choose_model(MEDIUM, IDLE, P).model == SMALL  # tie -> small


def test_queue_term_is_clipped_and_weighted():
    # Agent load favours small by 0.5; a huge big-model queue clips to -1, times w_q.
    load = {BIG: Load(0.0, 50.0), SMALL: Load(0.5, 0.0)}
    d = choose_model(MEDIUM, load, DispatchParams(w_q=0.4))
    assert d.score == pytest.approx(0.5 - 0.4) and d.model == BIG


def test_random_policy_uses_both_models():
    rng = random.Random(0)
    picks = [choose_random(rng).model for _ in range(200)]
    assert 60 < picks.count(BIG) < 140


def test_weights_can_turn_off_either_term():
    # Agent load favours big, queue load favours small.
    load = {BIG: Load(0.0, 0.9), SMALL: Load(0.8, 0.0)}
    assert choose_model(MEDIUM, load, DispatchParams(w_a=1, w_q=0)).model == BIG
    assert choose_model(MEDIUM, load, DispatchParams(w_a=0, w_q=1)).model == SMALL
    assert choose_model(MEDIUM, load, DispatchParams(w_a=0, w_q=0)).model == SMALL  # score 0


def test_failed_prediction_falls_to_load_band():
    assert choose_model(None, {BIG: Load(0, 0), SMALL: Load(1, 0)}, P).model == BIG


# --- SessionTable ---------------------------------------------------------------

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_session_lifecycle_and_idle_cleanup():
    clock = Clock()
    table = SessionTable(idle_timeout_s=600, clock=clock)
    s = table.begin_request("a")
    assert (s.current_step, s.status, s.start_time) == (1, Status.LLM, 1000.0)
    table.end_llm("a")
    clock.t += 30
    s = table.begin_request("a")
    assert (s.current_step, s.start_time, s.last_active_time) == (2, 1000.0, 1030.0)

    table.begin_request("idle")
    clock.t += 601
    table.begin_request("fresh")
    removed, expired = table.finish("fresh")
    assert removed and sorted(expired) == ["a", "idle"] and len(table) == 0
    assert table.finish("missing") == (False, [])
    table.end_llm("missing")  # no error for a session already removed


# --- predictor helpers -------------------------------------------------------------

def test_extract_issue():
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "Fix it.\n<issue>\nboom\n</issue>\n"},
            {"role": "user", "content": "<issue>later</issue>"}]
    assert extract_issue(msgs) == "boom"
    parts = [{"role": "user", "content": [{"type": "text", "text": "<pr_description>x</pr_description>"}]}]
    assert extract_issue(parts) == "x"
    assert extract_issue([{"role": "user", "content": " plain "}]) == "plain"
    assert extract_issue([]) == ""


def test_clef_predictor_request_and_failure():
    sent = []

    def handler(request):
        sent.append((request.url.path, json.loads(request.content)))
        if sent[-1][1]["state"]["issue"] == "boom":
            return httpx.Response(500)
        return httpx.Response(200, json={"answers": {"difficulty": {"score": 2.0}}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            p = ClefPredictor(url="http://clef:30000/", model="Cloudflare/clef", timeout_s=5,
                              http=http)
            return await p.score("bug"), await p.score("boom")

    ok, failed = asyncio.run(run())
    assert ok == 2.0 and failed is None
    path, body = sent[0]
    assert path == "/v1/systemone"
    assert body == {"model": "Cloudflare/clef", "state": {"issue": "bug"}, "questions": QUESTION}


def test_parse_args_policy():
    base = ["--big-url", "http://b/", "--small-url", "http://s", "--big-capacity", "1",
            "--small-capacity", "2"]
    cfg, _, _ = parse_args(base)
    assert cfg.policy == RANDOM and cfg.big.url == "http://b"
    with pytest.raises(SystemExit):
        parse_args([*base, "--policy", DIFFICULTY_AWARE])
    cfg, _, _ = parse_args([*base, "--policy", DIFFICULTY_AWARE, "--predictor-url", "http://c",
                            "--q-ref-ms", "500"])
    assert cfg.policy == DIFFICULTY_AWARE and cfg.params.q_ref_ms == 500


def test_handoff_step_by_mean_and_by_difficulty_level():
    mean = DispatchParams(handoff_frac=0.35, handoff_by=HANDOFF_MEAN)
    level = DispatchParams(handoff_frac=0.35, handoff_by=HANDOFF_DIFFICULTY)
    assert {handoff_step(d, mean) for d in (0.5, 1.2, 1.5, 2.0, None)} == {29}
    assert [handoff_step(d, level) for d in (0.5, 1.2, 1.5, 2.0)] == [23, 28, 31, 35]
    assert handoff_step(None, level) == 29  # failed prediction: overall mean


# --- server -----------------------------------------------------------------------

class FakePredictor:
    def __init__(self, value):
        self.value, self.issues = value, []

    async def score(self, issue, repo=None):
        self.issues.append(issue)
        self.repos = getattr(self, "repos", []) + [repo]
        return self.value


def streamed(status, data, content_type):
    # A plain content= response arrives already read, so the proxy could not stream it.
    return httpx.Response(status, stream=httpx.ByteStream(data),
                          headers={"content-type": content_type})


def make_client(difficulty, upstream_status=200, fail=False, policy=DIFFICULTY_AWARE,
                decision_log=None, params=P):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/load/prefill_queue":
            return httpx.Response(200, json={"estimated_prefill_queue_ms": 0.0})
        if fail:
            raise httpx.ConnectError("down")
        body = json.loads(request.content)
        seen.append((request.url.host, body))
        if body.get("stream"):
            sse = b'data: {"x": 1}\n\ndata: [DONE]\n\n'
            return streamed(upstream_status, sse, "text/event-stream")
        return streamed(upstream_status, json.dumps({"host": request.url.host}).encode(),
                        "application/json")

    cfg = Config(big=ModelEndpoint(BIG, "http://big", "big-model", 10),
                 small=ModelEndpoint(SMALL, "http://small", None, 10),
                 params=params, policy=policy, seed=0, poll_interval_s=0.05,
                 decision_log=decision_log)
    predictor = FakePredictor(difficulty)
    app = create_app(cfg, predictor=predictor, transport=httpx.MockTransport(handler))
    return app, predictor, seen


def chat(client, sid, stream=False, issue="bug"):
    return client.post("/v1/chat/completions", json={
        "SessionId": sid, "model": "client-model", "stream": stream,
        "messages": [{"role": "user", "content": f"<issue>{issue}</issue>"}]})


def test_server_assigns_once_and_tracks_status():
    app, predictor, seen = make_client(difficulty=HARD)
    with TestClient(app) as client:
        r = chat(client, "s1")
        assert r.status_code == 200 and r.json() == {"host": "big"}
        _, body = seen[-1]
        assert body["model"] == "big-model" and "SessionId" not in body
        assert predictor.issues == ["bug"]

        predictor.value = EASY  # later steps keep the session's model
        r = chat(client, "s1", stream=True)
        assert r.text.endswith("data: [DONE]\n\n") and seen[-1][0] == "big"
        assert predictor.issues == ["bug"]

        s = app.state.sessions.get("s1")
        assert (s.current_step, s.status, s.model) == (2, Status.TOOL_CALL, BIG)

        info = client.get("/sessions").json()
        assert info["load"][BIG]["active_sessions"] == 1

        r = client.post("/session/finish", json={"SessionId": "s1"})
        assert r.json() == {"removed": True, "expired": [], "active_sessions": 0}


def test_small_model_keeps_client_model_name():
    app, _, seen = make_client(difficulty=EASY)
    with TestClient(app) as client:
        chat(client, "s2")
    assert seen[-1][0] == "small" and seen[-1][1]["model"] == "client-model"


def test_upstream_error_status_is_relayed_and_marks_tool_call():
    app, _, _ = make_client(difficulty=HARD, upstream_status=500)
    with TestClient(app) as client:
        assert chat(client, "s3").status_code == 500
        assert app.state.sessions.get("s3").status == Status.TOOL_CALL


def test_unreachable_upstream_returns_502_and_marks_tool_call():
    app, _, _ = make_client(difficulty=HARD, fail=True)
    with TestClient(app) as client:
        assert chat(client, "s4").status_code == 502
        assert app.state.sessions.get("s4").status == Status.TOOL_CALL


def test_random_policy_skips_the_predictor():
    app, predictor, _ = make_client(difficulty=HARD, policy=RANDOM)
    with TestClient(app) as client:
        for i in range(20):
            assert chat(client, f"r{i}").status_code == 200
        models = {s["model"] for s in client.get("/sessions").json()["sessions"]}
    assert predictor.issues == [] and models == {BIG, SMALL}


def test_missing_session_id_is_rejected():
    app, _, _ = make_client(difficulty=MEDIUM)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json={"messages": []})
        assert r.status_code == 400
        assert client.post("/session/finish", json={}).status_code == 400


def test_decision_log_records_each_assignment_once(tmp_path):
    path = tmp_path / "decisions.jsonl"
    app, _, _ = make_client(difficulty=HARD, decision_log=str(path))
    with TestClient(app) as client:
        chat(client, "d1")
        chat(client, "d1")
        chat(client, "d2")
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    assert [(r["session_id"], r["model"], r["difficulty"]) for r in rows] == [
        ("d1", BIG, HARD), ("d2", BIG, HARD)]
    assert rows[1]["load"][BIG] == {"active_sessions": 1, "A": 0.1, "Q": 0.0}


def test_handoff_moves_session_to_small_after_its_steps(tmp_path):
    path = tmp_path / "decisions.jsonl"
    params = DispatchParams(handoff_frac=0.35, handoff_by=HANDOFF_DIFFICULTY)
    app, predictor, seen = make_client(difficulty=0.5, policy=HANDOFF, decision_log=str(path),
                                       params=params)  # level 1: 23 steps on the big model
    with TestClient(app) as client:
        for _ in range(25):
            assert chat(client, "h1").status_code == 200
        load = client.get("/sessions").json()["load"]
    assert [host for host, _ in seen] == ["big"] * 23 + ["small"] * 2
    assert len(predictor.issues) == 1
    assert (load[BIG]["active_sessions"], load[SMALL]["active_sessions"]) == (0, 1)
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    assert [(r["model"], r.get("handoff_step"), r.get("event"), r.get("step")) for r in rows] == [
        (BIG, 23, None, None), (SMALL, None, "handoff", 24)]
    assert rows[1]["load"][BIG]["active_sessions"] == 1


def test_parse_args_handoff():
    base = ["--big-url", "http://b", "--small-url", "http://s", "--big-capacity", "1",
            "--small-capacity", "2", "--policy", HANDOFF]
    with pytest.raises(SystemExit):
        parse_args(base)  # needs the predictor
    cfg, _, _ = parse_args([*base, "--predictor-url", "http://c", "--handoff-by", "difficulty"])
    assert (cfg.policy, cfg.params.handoff_frac, cfg.params.handoff_by) == (
        HANDOFF, 0.35, HANDOFF_DIFFICULTY)
    with pytest.raises(SystemExit):
        parse_args([*base, "--predictor-url", "http://c", "--handoff-frac", "0"])


# --- priority (docs/priority_management.md) ----------------------------------------

from dispatcher import priority as prio
from dispatcher.config import (
    PRIO_FCFS,
    PRIO_REMAINING,
    PRIO_REMAINING_AGE,
    PRIO_REMAINING_STEPS,
    SINGLE,
    PriorityParams,
)
from predictor.progress_predictor import state_from_messages


def test_priority_functions():
    p = PriorityParams(a_s=400.0, w=0.5)
    assert prio.q2_fraction(1.5) == 0.5 and prio.q2_fraction(3.4) == 1.0
    assert prio.estimate(2.0, 0.25, p) == 600.0
    # 600 s estimated at t=100, now t=800: 100 s past the estimate -> negative, not clipped.
    assert prio.priority(PRIO_REMAINING, 800, 50, 600.0, 100, p, epoch=0) == -100
    assert prio.priority(PRIO_REMAINING_AGE, 800, 50, 600.0, 100, p, epoch=0) == -100 - 375
    assert prio.priority(PRIO_FCFS, 800, 50, None, None, p, epoch=10) == 40
    assert prio.priority("none", 800, 50, None, None, p, epoch=0) is None
    # v2: 60 x 2 x (1 - 0.25) = 90 steps estimated after 20 steps; 25 done -> 85, any clock.
    ps = PriorityParams(mode=PRIO_REMAINING_STEPS, b_steps=60.0)
    assert prio.estimate(2.0, 0.25, ps) == 90.0
    assert prio.priority(PRIO_REMAINING_STEPS, 9999, 50, 90.0, None, ps, epoch=0,
                         done=25, k_u=20) == 85
    assert prio.priority(PRIO_REMAINING_STEPS, 0, 50, 90.0, None, ps, epoch=0,
                         done=120, k_u=20) == -10


def test_extract_issue_unwraps_the_swebench_template():
    msg = "<pr_description>\nConsider the following PR description:\nline 1\r\n\n</pr_description>"
    assert extract_issue([{"role": "user", "content": msg}]) == "line 1\r\n"


def _agent_messages(n_steps, issue="bug"):
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": f"<issue>{issue}</issue>"}]
    for i in range(n_steps):
        args = json.dumps({"command": f"cmd{i}"})
        msgs.append({"role": "assistant", "content": f"note{i}", "tool_calls": [
            {"type": "function", "function": {"name": "bash", "arguments": args}}]})
        msgs.append({"role": "tool", "content": f"<returncode>0</returncode><output>o{i}</output>"})
    return msgs


def test_progress_state_from_chat_messages():
    state, k = state_from_messages("o/r", _agent_messages(10))
    assert k == 10 and state["repo"] == "o/r" and state["issue"] == "bug"
    assert state["commands_run"] == 10 and len(state["earlier_steps"]) == 2
    assert state["earlier_steps"][0] == "1: cmd0 -> exit 0"
    assert [s["step"] for s in state["recent_steps"]] == list(range(3, 11))
    assert state["recent_steps"][-1]["output"] == "o9"


class FakeProgress:
    def __init__(self, score):
        self.score, self.states = score, []

    async def progress(self, state):
        self.states.append(state)
        return self.score


def make_single(mode, clock, difficulty=1.5, q2_score=1.5, log=None):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return streamed(200, b"{}", "application/json")

    cfg = Config(big=ModelEndpoint(BIG, "http://engine", None, 24), small=None, params=P,
                 policy=SINGLE, priority=PriorityParams(mode=mode, a_s=400.0, b_steps=60.0,
                                                        w=0.5, q2_every=2),
                 priority_log=log)
    progress = FakeProgress(q2_score)
    app = create_app(cfg, predictor=FakePredictor(difficulty), progress=progress,
                     transport=httpx.MockTransport(handler), clock=clock)
    return app, progress, seen


def agent_step(client, sid, n_done):
    return client.post("/v1/chat/completions", json={
        "SessionId": sid, "model": "m", "messages": _agent_messages(n_done)})


def test_single_fcfs_priority_is_the_arrival_time():
    clock = Clock()  # t = 1000 = the dispatcher's epoch
    app, _, seen = make_single(PRIO_FCFS, clock)
    with TestClient(app) as client:
        clock.t = 1030
        client.post("/session/arrive", json={"SessionId": "a", "arrival": 1020, "repo": "o/r"})
        clock.t = 1100
        assert agent_step(client, "a", 0).status_code == 200
        agent_step(client, "a", 1)
    assert [b["priority"] for b in seen] == [20, 20]


def test_single_remaining_counts_down_and_refreshes_with_q2(tmp_path):
    clock = Clock()
    log = tmp_path / "priority.jsonl"
    app, progress, seen = make_single(PRIO_REMAINING, clock, log=str(log))
    with TestClient(app) as client:
        client.post("/session/arrive", json={"SessionId": "a", "arrival": 1000, "repo": "o/r"})
        clock.t = 1100
        agent_step(client, "a", 0)  # step 1: 400 x 1.5 = 600 at arrival, 100 s ago
        clock.t = 1200
        agent_step(client, "a", 1)  # step 2: no Q2 yet
        clock.t = 1300
        agent_step(client, "a", 2)  # step 3: 2 steps done -> Q2 sent at t=1300
        for _ in range(100):
            if app.state.sessions.get("a").q2_step == 2:
                break
            time.sleep(0.01)
        clock.t = 1350
        agent_step(client, "a", 3)  # Q2 1.5 -> 0.5: 400 x 1.5 x 0.5 = 300 at 1300
    assert [b["priority"] for b in seen] == [500, 400, 300, 250]
    assert progress.states[0]["commands_run"] == 2 and progress.states[0]["repo"] == "o/r"
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    q2 = [r for r in rows if r["event"] == "q2"]
    assert len(q2) == 1 and q2[0]["remaining_est"] == 300.0 and q2[0]["sent"] == 1300


def test_single_remaining_steps_counts_down_per_step_not_per_second(tmp_path):
    clock = Clock()
    log = tmp_path / "priority.jsonl"
    app, _, seen = make_single(PRIO_REMAINING_STEPS, clock, log=str(log))
    with TestClient(app) as client:
        client.post("/session/arrive", json={"SessionId": "a", "arrival": 1000, "repo": "o/r"})
        clock.t = 1100
        agent_step(client, "a", 0)  # 0 done: 60 x 1.5 = 90 steps
        clock.t = 5000  # a long wait changes nothing
        agent_step(client, "a", 1)  # 1 done: 89
        agent_step(client, "a", 2)  # 2 done: 88, Q2 sent with k_u = 2
        for _ in range(100):
            if app.state.sessions.get("a").q2_step == 2:
                break
            time.sleep(0.01)
        clock.t = 9000
        agent_step(client, "a", 3)  # Q2 0.5: 60 x 1.5 x 0.5 = 45 at k_u = 2; 3 done -> 44
    assert [b["priority"] for b in seen] == [90, 89, 88, 44]
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    req = [r for r in rows if r["event"] == "request"]
    assert [r["remaining"] for r in req] == [90.0, 89.0, 88.0, 44.0]
    assert [r["est_step"] for r in req] == [0, 0, 0, 2]


def test_single_remaining_age_and_failed_difficulty_fallback():
    clock = Clock()
    app, _, seen = make_single(PRIO_REMAINING_AGE, clock, difficulty=None)
    with TestClient(app) as client:
        clock.t = 1100  # no /session/arrive: arrival = first request
        agent_step(client, "a", 0)
        clock.t = 1200
        agent_step(client, "a", 1)
    fallback = PriorityParams().difficulty_fallback * 400.0
    assert [b["priority"] for b in seen] == [round(fallback), round(fallback - 100 - 50)]


def test_parse_args_single_priority():
    base = ["--policy", "single", "--big-url", "http://e", "--big-capacity", "24"]
    cfg, _, _ = parse_args(base)
    assert cfg.small is None and cfg.priority.mode == "none" and list(cfg.endpoints) == [BIG]
    with pytest.raises(SystemExit):
        parse_args([*base, "--priority", "remaining"])  # needs Clef
    cfg, _, _ = parse_args([*base, "--priority", "remaining_age", "--priority-w", "0.5",
                            "--predictor-url", "http://c", "--q2-every", "10"])
    assert (cfg.priority.mode, cfg.priority.w, cfg.priority.q2_every) == ("remaining_age", 0.5, 10)
    cfg, _, _ = parse_args([*base, "--priority", "remaining_steps", "--priority-b", "55",
                            "--predictor-url", "http://c"])
    assert (cfg.priority.mode, cfg.priority.b_steps, cfg.priority.by_steps) == (
        "remaining_steps", 55.0, True)
    with pytest.raises(SystemExit):
        parse_args([*base, "--priority", "remaining_steps"])  # needs Clef
    with pytest.raises(SystemExit):
        parse_args(["--big-url", "http://b", "--big-capacity", "1"])  # random needs small
