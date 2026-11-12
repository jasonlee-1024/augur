#!/usr/bin/env python3
"""M4 -- ask Jev for the latency class, given the recent calls with the same tool name.

The 300 sessions replay as one stream (training sessions first, then test). For
each test call, the most recent `--window` calls that used the same tool are
put in the state together with the pending call, each history entry carrying
the latency class that was actually observed. Jev answers a Choice over the
three classes and the one it puts most probability on is the prediction.

Note what this asks of the model. The TypeSafe guidance is that Jev judges the
content in front of it and code makes the decision; here the question is a
prediction about what a machine will do next, which is the harder direction.
That is the point of the experiment -- M1/M2 bound what a lookup achieves, and
this measures whether in-context history beats them.

Answers are cached on disk by (session, call index, window), so reruns are free.

    uv run python predictor/eval/m4_jev_history.py trace/raw/<tag>/tool_calls.csv
    uv run python predictor/eval/m4_jev_history.py <table> --limit 50   # smoke test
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, min_latency_default=DEFAULT_GATE_MS)
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                    help="how many recent same-tool calls Jev sees (default 50)")
    ap.add_argument("--model", default="jev-latest")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None,
                    help="only score the first N test calls")
    ap.add_argument("--cache", type=Path, default=None,
                    help="answer cache (default: alongside the table)")
    args = ap.parse_args()

    train, test, full_test = prepare(args)
    preceding = build_history_index(train, full_test)
    cache = args.cache or args.table.parent / f"jev_m4_w{args.window}.jsonl"

    def history_for(call):
        return recency_filter(preceding(call), call, by_head=False,
                              min_latency_ms=args.history_min_ms)

    print(f"\n  window={args.window}  history-min={args.history_min_ms:.0f}ms  "
          f"model={args.model}  cache={cache}")
    answers = run_jev(test, history_for, args.window, cache, args.model,
                      args.concurrency, args.limit, args.history_min_ms)

    records = [(a["predicted"], a["actual"]) for a in answers]
    summary = report(f"M4 Jev + {args.window} recent same-tool calls", records)
    if args.out:
        save_results(args.out, summary, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
