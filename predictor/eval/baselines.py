#!/usr/bin/env python3
"""Score tool-latency predictors against the cheap baselines they must beat.

Every predictor -- the JEV-features-plus-ridge one, the in-context one, or a
lookup table -- implements the same two-argument call: the tool call about to
run, and the calls already finished. Evaluation is streaming, so a predictor
only ever sees history that genuinely preceded the call it is scoring. That
rules out the leak that would otherwise flatter anything using history.

Results are reported three ways, because they answer different questions:

  log10-MAE / within-2x   how good the point estimate is
  P(>T) accuracy          how good the keep-or-evict call is
  false-evict/false-keep  split out, since their costs are not symmetric --
                          a needless evict pays a full reprefill, a needless
                          keep only holds HBM a while longer

and broken out by how much the predictor had to work with: an exact repeat of
a command seen earlier in the session, merely the same program, or nothing.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

Call = dict
Predictor = Callable[[Call, Sequence[Call]], float]

# Where keeping the KV cache stops paying for itself. Standing in for the
# reprefill cost until we measure it on the real backend.
DEFAULT_THRESHOLD_MS = 1000.0


def load(path: Path, op: str = "exec_command") -> list[Call]:
    rows = []
    for r in csv.DictReader(path.open()):
        if op and r["op"] != op:
            continue
        r["latency_ms"] = float(r["total_wait_ms"])
        r["call_idx"] = int(r["call_idx"])
        for k in ("n_segments", "runs_tests", "runs_python", "read_only", "has_heredoc", "cmd_len"):
            r[k] = int(r[k] or 0)
        rows.append(r)
    # Replay in the order the agent issued them.
    rows.sort(key=lambda r: (r["instance_id"], r["call_idx"]))
    return rows


def tier_of(call: Call, history: Sequence[Call]) -> str:
    """How much the predictor has to go on for this call."""
    same_session = [h for h in history if h["instance_id"] == call["instance_id"]]
    if any(h["cmd"] == call["cmd"] for h in same_session):
        return "exact-in-session"
    if any(h["cmd_head"] == call["cmd_head"] for h in same_session):
        return "head-in-session"
    return "cold"


# --- baselines ---------------------------------------------------------------
# Each is online: it may read `history`, never the call's own latency.

def global_median(call: Call, history: Sequence[Call]) -> float:
    return statistics.median([h["latency_ms"] for h in history]) if history else 100.0


def head_median(call: Call, history: Sequence[Call]) -> float:
    same = [h["latency_ms"] for h in history if h["cmd_head"] == call["cmd_head"]]
    return statistics.median(same) if same else global_median(call, history)


def semantic_median(call: Call, history: Sequence[Call]) -> float:
    """Group on the features a JEV extractor would plausibly produce.

    This is the ceiling for anything that classifies the command without
    recognising the specific one, so a learned model over the same features
    has to clear it to be worth its inference cost.
    """
    key = (call["cmd_head"], call["runs_tests"], call["read_only"])
    same = [h["latency_ms"] for h in history
            if (h["cmd_head"], h["runs_tests"], h["read_only"]) == key]
    return statistics.median(same) if same else head_median(call, history)


def session_exact_then_head(call: Call, history: Sequence[Call]) -> float:
    """Reuse this session's last measurement of the very same command."""
    same = [h["latency_ms"] for h in history
            if h["instance_id"] == call["instance_id"] and h["cmd"] == call["cmd"]]
    return same[-1] if same else head_median(call, history)


BASELINES: dict[str, Predictor] = {
    "global-median": global_median,
    "head-median": head_median,
    "head+semantic-median": semantic_median,
    "exact-repeat-then-head": session_exact_then_head,
}


# --- scoring -----------------------------------------------------------------

def evaluate(rows: list[Call], predictor: Predictor, threshold: float) -> dict:
    out: list[tuple[float, float, str]] = []
    history: list[Call] = []
    for call in rows:
        # Warm up on the first slice rather than scoring predictions made with
        # no history at all, which says more about the warm-up than the model.
        if len(history) >= 20:
            out.append((max(predictor(call, history), 1.0), call["latency_ms"],
                        tier_of(call, history)))
        history.append(call)
    return {"rows": out}


def summarise(name: str, result: dict, threshold: float, tier: str | None = None) -> None:
    s = [(p, a) for p, a, t in result["rows"] if tier is None or t == tier]
    if not s:
        print(f"  {name:<24} (no calls)")
        return
    mae = statistics.mean(abs(math.log10(p) - math.log10(max(a, 1))) for p, a in s)
    w2 = sum(1 for p, a in s if 0.5 <= p / max(a, 1) <= 2) / len(s)
    long_pred = [(p > threshold, a > threshold) for p, a in s]
    acc = sum(1 for p, a in long_pred if p == a) / len(s)
    short = [x for x in long_pred if not x[1]] or [(0, 0)]
    long_ = [x for x in long_pred if x[1]] or [(0, 0)]
    false_evict = sum(1 for p, _ in short if p) / len(short)
    false_keep = sum(1 for p, _ in long_ if not p) / len(long_)
    print(f"  {name:<24} n={len(s):<4} MAE={mae:.3f} within2x={w2*100:>5.1f}% "
          f"acc={acc*100:>5.1f}% false-evict={false_evict*100:>5.1f}% "
          f"false-keep={false_keep*100:>5.1f}%")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("table", type=Path, help="tool_calls.csv from analyze_trace.py")
    ap.add_argument("--threshold-ms", type=float, default=DEFAULT_THRESHOLD_MS)
    args = ap.parse_args()

    rows = load(args.table)
    print(f"=== {len(rows)} exec calls over {len({r['instance_id'] for r in rows})} sessions, "
          f"threshold {args.threshold_ms:.0f}ms")

    results = {n: evaluate(rows, p, args.threshold_ms) for n, p in BASELINES.items()}
    tiers = defaultdict(int)
    for _, _, t in next(iter(results.values()))["rows"]:
        tiers[t] += 1
    total = sum(tiers.values())
    print("  tier mix: " + "  ".join(f"{k}={v} ({100*v/total:.1f}%)" for k, v in sorted(tiers.items())))

    print("\n=== all scored calls")
    for n, r in results.items():
        summarise(n, r, args.threshold_ms)
    for tier in ("exact-in-session", "head-in-session", "cold"):
        print(f"\n=== {tier}")
        for n, r in results.items():
            summarise(n, r, args.threshold_ms, tier)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
