#!/usr/bin/env python3
"""Flatten a collected trace into a per-tool-call table and report on it.

Four things here are not obvious from the raw session files:

* Codex drives tools in Code Mode, so a tool input is a JavaScript snippet
  (`await tools.exec_command({cmd:"..."})`), not a command. Both the operation
  and the shell command have to be recovered from it, and only exec_command
  carries a command at all -- apply_patch and write_stdin do not.

* A command that outlives its `yield_time_ms` does not block. Code Mode
  detaches it, returns a SESSION_ID, and the model polls with write_stdin.
  A slow command is therefore spread over several tool calls, and its cost is
  the exec call plus every poll that follows on the same session id.

* Latency is taken from the custom_tool_call -> custom_tool_call_output
  envelope. The CommandExecution records carry item.duration, but that times
  only the spawn handoff whenever a process exits before Codex's first poll,
  which censors 62% of calls at single-digit microseconds. The envelope is
  uncensored, and it is also the quantity a scheduler cares about: how long
  the model sits waiting. The command's own runtime is available separately as
  wall_time_seconds inside the output.

* One command string is often several commands joined by && or ;, so its
  latency is a sum over parts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# Programs that only read state. A call built entirely from these is cheap for
# reasons a predictor can see without running it.
READ_ONLY = {"sed", "cat", "head", "tail", "ls", "grep", "rg", "find", "wc",
             "pwd", "echo", "which", "stat", "file", "cut", "sort", "uniq"}
TEST_RE = re.compile(r"\bpytest\b|\bunittest\b|\btox\b|bin/test\b|sympy\.test\b|runtests")
# Only a top-level `await tools.X(` names the operation; `functools.wraps` and
# friends appear inside heredoc'd python and must not be mistaken for one.
OP_RE = re.compile(r"await\s+tools\.(\w+)\s*\(")
WALL_RE = re.compile(r'"wall_time_seconds":\s*([0-9.]+)')
SESSION_RE = re.compile(r'SESSION_ID=(\d+)|"session_id":\s*(\d+)')


def parse_ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000


JS_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f",
              "v": "\v", "0": "\0", '"': '"', "'": "'", "\\": "\\", "/": "/"}


def js_decode_at(s: str, start: int) -> str | None:
    r"""Decode a JS double-quoted string the JSON scanner rejected.

    JS string escaping is almost a superset of JSON's: an unrecognised escape
    such as `\i` is a syntax error to JSON but in JS just yields the character
    itself. Scanning by hand recovers those commands instead of dropping them.
    """
    if start >= len(s) or s[start] != '"':
        return None
    out: list[str] = []
    i = start + 1
    while i < len(s):
        c = s[i]
        if c == '"':
            return "".join(out)
        if c != "\\":
            out.append(c)
            i += 1
            continue
        if i + 1 >= len(s):
            return None
        e = s[i + 1]
        if e == "u" and i + 5 < len(s):
            try:
                out.append(chr(int(s[i + 2:i + 6], 16)))
                i += 6
                continue
            except ValueError:
                pass
        out.append(JS_ESCAPES.get(e, e))
        i += 2
    return None


def js_string_at(s: str, key: str) -> str | None:
    """Pull one double-quoted value out of a Code Mode JS call.

    The snippet is JS, not JSON, but its string escaping is nearly a subset of
    JSON's, so the JSON scanner decodes the value once we find where it begins.
    The handful of commands using a JS-only escape fall back to js_decode_at.
    """
    i = s.find(key + ':"')
    if i < 0:
        return None
    at = i + len(key) + 1
    try:
        value, _ = json.JSONDecoder().raw_decode(s, at)
    except ValueError:
        return js_decode_at(s, at)
    return value if isinstance(value, str) else None


def output_text(raw) -> str:
    """Codex stores the tool result as a JSON list of {type, text} parts."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return raw
    if isinstance(raw, list):
        return "\n".join(p.get("text", "") for p in raw if isinstance(p, dict))
    return str(raw)


def split_segments(cmd: str) -> list[str]:
    """Split a shell command on &&, ||, ; and | at the top level.

    Heredoc bodies are dropped first, since a `|` inside a python heredoc is
    not a pipe. This is approximate, which is fine -- it feeds a feature, not
    an executor.
    """
    body = re.sub(r"<<-?'?(\w+)'?.*?\n\1", " ", cmd, flags=re.S)
    return [p.strip() for p in re.split(r"&&|\|\||;|\|", body) if p.strip()]


def program_of(segment: str) -> str:
    """First real program name, skipping env assignments and wrappers."""
    for tok in segment.split():
        if "=" in tok and not tok.startswith("-") and tok.split("=")[0].isidentifier():
            continue        # VAR=value prefix
        if tok in {"cd", "sudo", "time", "env", "exec", "nohup"}:
            continue
        return tok.split("/")[-1]
    return ""


def features(cmd: str) -> dict:
    segs = split_segments(cmd)
    progs = [p for p in (program_of(s) for s in segs) if p]
    return {
        "cmd_head": progs[0] if progs else "",
        "programs": "|".join(sorted(set(progs))),
        "n_segments": len(segs),
        "runs_tests": int(bool(TEST_RE.search(cmd))),
        "runs_python": int(any(p.startswith("python") for p in progs)),
        "read_only": int(bool(progs) and all(p in READ_ONLY for p in progs)),
        "has_heredoc": int("<<" in cmd),
        "cmd_len": len(cmd),
    }


def empty_features(cmd_head: str) -> dict:
    """Feature row for a call with no command to read.

    cmd_head distinguishes the three reasons: the operation carries no command
    at all (apply_patch, write_stdin), the model sent `cmd:""` and really did
    run an empty shell, or the input could not be decoded.
    """
    return {"cmd_head": cmd_head, "programs": "", "n_segments": 0, "runs_tests": 0,
            "runs_python": 0, "read_only": 0, "has_heredoc": 0, "cmd_len": 0}


def load_session(path: Path) -> dict:
    """Return one session's tool calls and LLM turns, in order."""
    pending: dict[str, tuple[float, str]] = {}
    calls: list[dict] = []
    turns: list[dict] = []
    first_ts = last_ts = None

    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        payload = rec.get("payload") or {}
        stamp = rec.get("timestamp")
        if not stamp:
            continue
        t = parse_ts(stamp)
        first_ts = t if first_ts is None else min(first_ts, t)
        last_ts = t if last_ts is None else max(last_ts, t)

        # Per-turn token accounting rides on its own top-level record type;
        # the token_count events only carry running totals.
        if rec.get("type") == "token_usage_record":
            u = payload.get("usage") or {}
            if u.get("total_tokens"):
                turns.append({k: u.get(k) or 0 for k in
                              ("input_tokens", "cached_input_tokens",
                               "output_tokens", "reasoning_output_tokens")})
            continue

        kind = payload.get("type")
        if kind == "custom_tool_call":
            pending[payload.get("call_id")] = (t, payload.get("input", ""))
        elif kind == "custom_tool_call_output":
            start = pending.pop(payload.get("call_id"), None)
            if start is None:
                continue
            t0, raw = start
            op_match = OP_RE.search(raw)
            op = op_match.group(1) if op_match else (
                "apply_patch" if "*** Begin Patch" in raw else "unknown")
            cmd = js_string_at(raw, "cmd") if op == "exec_command" else None
            text = output_text(payload.get("output", ""))
            wall = WALL_RE.search(text)
            sid = SESSION_RE.search(text)
            yield_ms = re.search(r"yield_time_ms:(\d+)", raw)
            calls.append({
                "op": op,
                "started_at_ms": t0,
                "latency_ms": t - t0,
                "wall_time_ms": float(wall.group(1)) * 1000 if wall else None,
                "session_id": (sid.group(1) or sid.group(2)) if sid else
                              (js_string_at(raw, "session_id") or
                               (m.group(1) if (m := re.search(r"session_id:(\d+)", raw)) else None)),
                "detached": int(bool(sid)),
                "cmd": cmd or "",
                "yield_time_ms": int(yield_ms.group(1)) if yield_ms else None,
                **(features(cmd) if cmd else empty_features(
                    "" if op != "exec_command"
                    else "(noop)" if cmd == "" else "(unparsed)")),
            })

    # A detached command's true cost is its exec call plus the polls that chase
    # it, so fold each poll back into the exec that owns its session id.
    owner: dict[str, dict] = {}
    for c in calls:
        c["polls"] = 0
        c["total_wait_ms"] = c["latency_ms"]
        if c["op"] == "exec_command" and c["session_id"]:
            owner[c["session_id"]] = c
        elif c["op"] == "write_stdin" and c["session_id"] in owner:
            root = owner[c["session_id"]]
            root["polls"] += 1
            root["total_wait_ms"] += c["latency_ms"]

    return {"calls": calls, "turns": turns,
            "span_ms": (last_ts - first_ts) if first_ts is not None else 0.0}


def pct(values, f: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(int(len(s) * f), len(s) - 1)]


def describe(name: str, values: list[float], unit: str = "ms") -> None:
    if not values:
        print(f"  {name:<22} (none)")
        return
    print(f"  {name:<22} n={len(values):<5} mean={statistics.mean(values):>9.0f} "
          f"p50={pct(values,.5):>8.0f} p90={pct(values,.9):>9.0f} "
          f"p99={pct(values,.99):>9.0f} max={max(values):>9.0f} {unit}")


def variance_explained(rows: list[dict], keys: list[str], field="total_wait_ms") -> float:
    """Share of log-latency variance removed by conditioning on `keys`.

    Latency spans five orders of magnitude, so this works on log10(ms): a
    predictor that lands within a factor of two is useful, whereas a squared
    error in milliseconds would be decided entirely by the few slowest calls.
    Singleton groups are excluded -- they fit perfectly by construction.
    """
    groups: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        groups[tuple(str(r[k]) for k in keys)].append(math.log10(max(r[field], 1)))
    pooled = [v for g in groups.values() for v in g]
    if len(pooled) < 2:
        return float("nan")
    total = statistics.pvariance(pooled)
    sized = [g for g in groups.values() if len(g) > 1]
    counted = sum(len(g) for g in sized)
    if not counted or total == 0:
        return float("nan")
    within = sum(len(g) * statistics.pvariance(g) for g in sized) / counted
    return 1.0 - within / total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path, help="trace/raw/<tag> produced by fetch_trace.sh")
    ap.add_argument("--out", type=Path, default=None,
                    help="per-tool-call table (default: <bundle>/tool_calls.csv)")
    args = ap.parse_args()

    index = [json.loads(l) for l in (args.bundle / "index.jsonl").read_text().splitlines() if l.strip()]
    out_path = args.out or args.bundle / "tool_calls.csv"

    rows: list[dict] = []
    sessions: list[dict] = []
    for inst in index:
        for rel in inst.get("session_files") or []:
            s = load_session(args.bundle / rel)
            for i, c in enumerate(s["calls"]):
                rows.append({"instance_id": inst["instance_id"], "repo": inst["repo"],
                             "call_idx": i, **c})
            sessions.append({"n_calls": len(s["calls"]), "n_turns": len(s["turns"]),
                             "span_ms": s["span_ms"],
                             "tool_ms": sum(c["latency_ms"] for c in s["calls"]),
                             "turns": s["turns"]})

    execs = [r for r in rows if r["op"] == "exec_command"]

    print("=== coverage")
    print(f"  instances {len(index)}   sessions {len(sessions)}   tool calls {len(rows)}   "
          f"LLM turns {sum(s['n_turns'] for s in sessions)}")
    by_op = defaultdict(int)
    for r in rows:
        by_op[r["op"]] += 1
    print("  by operation: " + "  ".join(f"{k}={v}" for k, v in sorted(by_op.items(), key=lambda kv: -kv[1])))

    print("\n=== per instance")
    describe("tool calls", [s["n_calls"] for s in sessions], "")
    describe("LLM turns", [s["n_turns"] for s in sessions], "")
    describe("wall clock", [s["span_ms"] / 1000 for s in sessions], "s")

    print("\n=== tool-call latency (call -> output envelope, uncensored)")
    describe("all operations", [r["latency_ms"] for r in rows])
    describe("exec_command only", [r["latency_ms"] for r in execs])
    describe("  + its polls", [r["total_wait_ms"] for r in execs])
    wt = [r["wall_time_ms"] for r in execs if r["wall_time_ms"] is not None]
    describe("command wall time", wt)
    det = [r for r in execs if r["detached"]]
    print(f"  detached (outlived yield_time_ms): {len(det)}/{len(execs)}"
          f"   polls issued: {sum(r['polls'] for r in execs)}")
    lat = [r["total_wait_ms"] for r in execs]
    print(f"  >1s: {sum(1 for x in lat if x>1000)}   >10s: {sum(1 for x in lat if x>10000)}"
          f"   >30s: {sum(1 for x in lat if x>30000)}")

    print("\n=== where the wall clock goes")
    frac = [s["tool_ms"] / s["span_ms"] for s in sessions if s["span_ms"] > 0]
    print(f"  tool execution {statistics.mean(frac)*100:.1f}% of session wall time"
          f"   (LLM generation + overhead {100-statistics.mean(frac)*100:.1f}%)")

    turns = [t for s in sessions for t in s["turns"]]
    if turns:
        inp = [t["input_tokens"] for t in turns]
        cached = [t["cached_input_tokens"] for t in turns]
        print("\n=== prefix cache (Codex token_usage_record)")
        describe("input tokens", inp, "tok")
        describe("cached input tokens", cached, "tok")
        print(f"  aggregate prefix-cache hit rate: {sum(cached)/sum(inp)*100:.1f}%")
        describe("output tokens", [t["output_tokens"] for t in turns], "tok")
        describe("reasoning tokens", [t["reasoning_output_tokens"] for t in turns], "tok")

    print("\n=== latency by command head (exec_command, incl. polls)")
    by_head: dict[str, list[float]] = defaultdict(list)
    for r in execs:
        by_head[r["cmd_head"] or "(unparsed)"].append(r["total_wait_ms"])
    print(f"  {'head':<14}{'n':>5}{'p50':>9}{'p90':>10}{'max':>10}  p90/p10")
    for head, v in sorted(by_head.items(), key=lambda kv: -len(kv[1]))[:10]:
        print(f"  {head:<14}{len(v):>5}{pct(v,.5):>9.0f}{pct(v,.9):>10.0f}"
              f"{max(v):>10.0f}  {pct(v,.9)/max(pct(v,.1),1):>6.0f}x")

    print("\n=== log-latency variance removed by each feature set (exec_command)")
    for label, keys in [("repo only", ["repo"]),
                        ("command head", ["cmd_head"]),
                        ("command head + repo", ["repo", "cmd_head"]),
                        ("head + semantic features", ["cmd_head", "runs_tests", "read_only", "n_segments"]),
                        ("exact command string", ["cmd"]),
                        ("exact command + repo", ["repo", "cmd"])]:
        r2 = variance_explained(execs, keys)
        print(f"  {label:<26} R2 = {r2:>6.3f}" if r2 == r2 else f"  {label:<26} R2 = n/a")

    tests = [r["total_wait_ms"] for r in execs if r["runs_tests"]]
    if tests:
        print("\n=== within test-running calls alone")
        describe("runs_tests=1", tests)
        print(f"  p90/p10 = {pct(tests,.9)/max(pct(tests,.1),1):.0f}x -- the spread that "
              f"survives knowing it is a test command")

    cols = ["instance_id", "repo", "call_idx", "op", "started_at_ms", "latency_ms",
            "total_wait_ms", "wall_time_ms", "polls", "detached", "session_id",
            "cmd_head", "programs", "n_segments", "runs_tests", "runs_python",
            "read_only", "has_heredoc", "cmd_len", "yield_time_ms", "cmd"]
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
