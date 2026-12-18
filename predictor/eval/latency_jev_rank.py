#!/usr/bin/env python3
"""Rank tool calls by expected latency with Jev; evaluate only by Spearman.

Two methods, the same Score question (six ordered latency levels):

  history  Jev sees the most recent `--window` calls sharing the pending call's
           tool name and first command (widened to the tool name alone when no
           such call exists), each with its measured latency, plus the call.
  direct   Jev sees only the call (tool, command) and is asked its latency level.

Score = expected level (sum of level x probability, continuous). Evaluation:
Spearman with the measured latency, against Random (0) and the M2 baseline
(training median of the same tool + first command).

Data, split and gate follow common.py (200/100 sessions, seed 0). With
`--gate-ms 300` only calls still running at 300ms are scored, and the history
keeps only calls over 300ms, as in M5's gated run.

Outputs (results/latency/<method>_g<gate>_<digest>.*):
  answers.jsonl, requests.jsonl, errors.jsonl, first_request.json

    uv run python predictor/eval/latency_jev_rank.py --method history --limit 5
    uv run python predictor/eval/latency_jev_rank.py --method direct --gate-ms 300
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import difficulty_jev as d  # noqa: E402  (ask, sdk_questions, digest)
from common import (  # noqa: E402
    apply_gate, build_history_index, load_calls, recency_filter, split_sessions)

HERE = Path(__file__).resolve().parent
DEFAULT_TABLE = HERE.parents[1] / "trace" / "raw" / "gpt-6-luna-low-s0" / "tool_calls.csv"
OUT_DIR = HERE / "results" / "latency"

# --- The question (wording lives here only) --------------------------------------

LEVELS = [
    "Under 0.1 seconds.",
    "0.1 to 0.3 seconds.",
    "0.3 to 1 second.",
    "1 to 5 seconds.",
    "5 to 15 seconds.",
    "Over 15 seconds.",
]
QUESTIONS = {
    "history": {"latency": {
        "type": "score",
        "instructions": "How long will the command in `call_to_predict` take to run? "
                        "`recent_calls` lists earlier calls of the same kind with the "
                        "latency measured when they ran on this machine.",
        "criteria": LEVELS,
    }},
    "direct": {"latency": {
        "type": "score",
        "instructions": "How long will the command in `call_to_predict` take to run?",
        "criteria": LEVELS,
    }},
    "direct_llm": {"latency": {
        "type": "score",
        "instructions": "How long will the command in `call_to_predict` take to run? "
                        "`llm_output` is what the agent wrote when it issued this call.",
        "criteria": LEVELS,
    }},
}


def load_llm_outputs(table: Path) -> dict[tuple[str, int], dict]:
    """The agent's output for each tool call, keyed by (instance_id, call_idx).

    Per call: the assistant messages written since the previous tool result
    (often none) and the raw tool-call input exactly as the model emitted it.
    Reasoning items are encrypted in these sessions, so they are not included.
    Calls are matched to tool_calls.csv by order; sessions whose call count
    does not match the table are skipped.
    """
    import csv
    bundle = table.parent
    counts: dict[str, int] = {}
    for r in csv.DictReader(table.open()):
        counts[r["instance_id"]] = counts.get(r["instance_id"], 0) + 1
    out: dict[tuple[str, int], dict] = {}
    for line in (bundle / "index.jsonl").read_text().splitlines():
        e = json.loads(line)
        calls, pending = [], []
        for sf in e["session_files"]:
            for raw in (bundle / sf).read_text().splitlines():
                r = json.loads(raw)
                p = r.get("payload") or {}
                if r.get("type") != "response_item":
                    continue
                if p.get("type") == "message" and p.get("role") == "assistant":
                    pending += [c.get("text", "") for c in p.get("content", [])
                                if c.get("type") == "output_text"]
                elif p.get("type") in ("custom_tool_call", "function_call"):
                    calls.append({"messages": pending,
                                  "tool_call_input": p.get("input", p.get("arguments", ""))})
                    pending = []
                elif p.get("type") in ("custom_tool_call_output", "function_call_output"):
                    pending = []
        if len(calls) != counts.get(e["instance_id"], -1):
            continue
        for i, c in enumerate(calls):
            out[(e["instance_id"], i)] = c
    return out


def fmt_latency(ms: float) -> str:
    return f"{ms / 1000:.2f} s"


def build_state(method: str, call: dict, history: list[dict], window: int,
                llm: dict | None = None) -> dict:
    target = {"tool": call["op"], "command": call["cmd"]}
    if method == "direct":
        return {"call_to_predict": target}
    if method == "direct_llm":
        return {"llm_output": llm, "call_to_predict": target}
    return {
        "recent_calls": [{"tool": h["op"], "command": h["cmd"],
                          "measured_latency": fmt_latency(h["latency_ms"])}
                         for h in history[-window:]],
        "call_to_predict": target,
    }


def m2_medians(train: list[dict], history_min_ms: float):
    """Training median by (tool, first command), falling back to tool, then all."""
    pool = [c for c in train if c["latency_ms"] > history_min_ms]
    by_head, by_tool = {}, {}
    for c in pool:
        by_head.setdefault((c["op"], c["cmd_head"]), []).append(c["latency_ms"])
        by_tool.setdefault(c["op"], []).append(c["latency_ms"])
    overall = statistics.median(c["latency_ms"] for c in pool)

    def predict(call: dict) -> float:
        k = (call["op"], call["cmd_head"])
        if call["op"] == "exec_command" and k in by_head:
            return statistics.median(by_head[k])
        if call["op"] in by_tool:
            return statistics.median(by_tool[call["op"]])
        return overall
    return predict


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=list(QUESTIONS), required=True)
    ap.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    ap.add_argument("--gate-ms", type=float, default=0.0,
                    help="only score calls still running at this age; the history is "
                         "conditioned the same way (default 0 = all calls)")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--model", default="jev-1.14.0")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first K calls (0 = all)")
    args = ap.parse_args()

    calls = load_calls(args.table)
    train, test_all = split_sessions(calls)
    test = apply_gate(test_all, args.gate_ms)
    llm = load_llm_outputs(args.table) if args.method == "direct_llm" else {}
    if llm:
        n0 = len(test)
        test = [c for c in test if (c["instance_id"], c["call_idx"]) in llm]
        print(f"llm outputs matched for {len(test)}/{n0} calls")
    if args.limit:
        test = test[:args.limit]
    preceding = build_history_index(train, test_all)

    def history_for(call: dict) -> list[dict]:
        if args.method == "direct":
            return []
        narrow = recency_filter(preceding(call), call, by_head=True,
                                min_latency_ms=args.gate_ms)
        return narrow or recency_filter(preceding(call), call, by_head=False,
                                        min_latency_ms=args.gate_ms)

    wire = QUESTIONS[args.method]
    dig = d.digest(wire)
    stem = f"{args.method}_g{int(args.gate_ms)}_{dig}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ans_path = OUT_DIR / f"{stem}.answers.jsonl"
    req_path = OUT_DIR / f"{stem}.requests.jsonl"
    err_path = OUT_DIR / f"{stem}.errors.jsonl"
    first_path = OUT_DIR / f"{stem}.first_request.json"

    key = lambda c: f"{c['instance_id']}#{c['call_idx']}"  # noqa: E731
    done: dict[str, dict] = {}
    if ans_path.exists():
        for line in ans_path.read_text().splitlines():
            r = json.loads(line)
            if r["model"] == args.model:
                done[r["key"]] = r
    todo = [c for c in test if key(c) not in done]
    print(f"method {args.method}, gate {args.gate_ms:.0f}ms, question {dig}, "
          f"model {args.model}: {len(test)} calls, {len(test) - len(todo)} cached, "
          f"{len(todo)} to request")

    if todo:
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise SystemExit("TYPESAFE_API_KEY is not set")
        from typesafe_sdk import TypeSafeClient
        questions = d.sdk_questions(wire)
        lock = threading.Lock()
        first_written = first_path.exists()
        with (TypeSafeClient(model=args.model) as client, ans_path.open("a") as af,
              req_path.open("a") as rf, err_path.open("a") as ef):
            def run(c: dict) -> None:
                nonlocal first_written
                hist = history_for(c)
                state = build_state(args.method, c, hist, args.window,
                                    llm.get((c["instance_id"], c["call_idx"])))
                req = {"key": key(c), "model": args.model, "state": state,
                       "questions": wire}
                with lock:
                    rf.write(json.dumps(req, ensure_ascii=False) + "\n")
                    rf.flush()
                    if not first_written:
                        first_path.write_text(json.dumps(req, indent=2, ensure_ascii=False))
                        print("=== first full request ===")
                        print(json.dumps(req, indent=2, ensure_ascii=False))
                        print("=== end first request ===")
                        first_written = True
                try:
                    raw = d.ask(client, state, questions)
                except RuntimeError as e:
                    with lock:
                        ef.write(json.dumps({"key": key(c), "error": str(e)}) + "\n")
                        ef.flush()
                    print(f"  ERROR {key(c)}: {e}", file=sys.stderr)
                    return
                rec = {"key": key(c), "model": args.model, "questions_digest": dig,
                       "latency_ms": c["latency_ms"],
                       "history_size": min(len(hist), args.window), "answers": raw}
                with lock:
                    af.write(json.dumps(rec) + "\n")
                    af.flush()
                    done[key(c)] = rec

            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                list(pool.map(run, todo))
        print(f"requests -> {req_path}\nfirst request -> {first_path}")

    # --- Report ---
    rows = [c for c in test if key(c) in done]
    if not rows:
        return 1
    lat = np.array([c["latency_ms"] for c in rows])
    jev = np.array([done[key(c)]["answers"]["latency"]["score"] for c in rows])
    m2 = m2_medians(train, args.gate_ms)
    base = np.array([m2(c) for c in rows])

    print(f"\n{'call':34}{'tool/head':>16}{'measured':>10}{'E[level]':>10}  probabilities")
    for c in rows[:20]:
        a = done[key(c)]["answers"]["latency"]
        probs = " ".join(f"{p:.2f}" for p in a.get("probabilities", {}).values())
        print(f"{key(c)[:34]:34}{(c['cmd_head'] or c['op'])[:16]:>16}"
              f"{fmt_latency(c['latency_ms']):>10}{a['score'] + 1:10.2f}  {probs}")
    if len(rows) > 20:
        print(f"  ... {len(rows) - 20} more")

    if len(rows) >= 3:
        print(f"\nn={len(rows)} calls (gate {args.gate_ms:.0f}ms)")
        print(f"{'predictor':36}{'Spearman with measured latency':>32}")
        print(f"{'Random':36}{0.0:32.3f}")
        print(f"{'M2 median (tool + first command)':36}{spearmanr(base, lat)[0]:32.3f}")
        print(f"{'Jev ' + args.method:36}{spearmanr(jev, lat)[0]:32.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
