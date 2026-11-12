#!/usr/bin/env python3
"""M5 -- as M4, but the history Jev sees shares the first command as well.

The only change from M4 is the filter on the recency window: calls must match
the pending call's tool name and, for exec_command, its first command too.
Everything else -- the stream, the state, the question, the scoring -- is
identical, so the gap between M4 and M5 is what narrowing the history buys.

The narrower filter can starve: a rare first command may have no earlier calls
at all, and the window then arrives short or empty. `--min-history` decides
what happens when it does -- fall back to M4's tool-name-only filter (the
default) or send the short window as it is.

    uv run python predictor/eval/m5_jev_head_history.py trace/raw/<tag>/tool_calls.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import (
    add_common_args,
    build_history_index,
    prepare,
    recency_filter,
    report,
    run_jev,
    save_results,
)

# Only calls still running at this age are worth a prediction: deciding
# keep-or-evict for a call that ends in 80ms saves nothing either way.
DEFAULT_GATE_MS = 300.0
DEFAULT_WINDOW = 50
DEFAULT_MIN_HISTORY = 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, min_latency_default=DEFAULT_GATE_MS)
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                    help="how many recent matching calls Jev sees (default 50)")
    ap.add_argument("--min-history", type=int, default=DEFAULT_MIN_HISTORY,
                    help="below this many matches, widen to M4's filter (default 1)")
    ap.add_argument("--no-widen", action="store_true",
                    help="send the short window instead of widening")
    ap.add_argument("--model", default="jev-latest")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None,
                    help="only score the first N test calls")
    ap.add_argument("--cache", type=Path, default=None,
                    help="answer cache (default: alongside the table)")
    args = ap.parse_args()

    train, test, full_test = prepare(args)
    preceding = build_history_index(train, full_test)
    cache = args.cache or args.table.parent / f"jev_m5_w{args.window}.jsonl"

    widened = 0

    def history_for(call):
        nonlocal widened
        narrow = recency_filter(preceding(call), call, by_head=True,
                                min_latency_ms=args.history_min_ms)
        if len(narrow) >= args.min_history or args.no_widen:
            return narrow
        widened += 1
        return recency_filter(preceding(call), call, by_head=False,
                              min_latency_ms=args.history_min_ms)

    print(f"\n  window={args.window}  history-min={args.history_min_ms:.0f}ms  "
          f"model={args.model}  cache={cache}")
    answers = run_jev(test, history_for, args.window, cache, args.model,
                      args.concurrency, args.limit, args.history_min_ms)
    if widened:
        print(f"  widened to the tool-name filter for {widened} calls")

    records = [(a["predicted"], a["actual"]) for a in answers]
    summary = report(f"M5 Jev + {args.window} recent same-tool+command calls", records)
    if args.out:
        save_results(args.out, summary, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
