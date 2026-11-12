#!/usr/bin/env python3
"""M7 -- M5 with a class-balanced history window.

M5 shows Jev the most recent matching calls, so the window inherits the
workload's own class mix: about five entries in six are short before the model
has looked at a single command. Under the nearest-neighbour wording that mix is
itself an argument for answering `short`.

M7 changes only which calls go in the window. It takes the most recent
`--per-class` calls of each class and re-sorts them by time, so the window
still reads as a history but carries no prior about how often each class
occurs. Everything else -- the Choice over three classes, the wording, the
tool-name-plus-first-command filter, the gate, the conditioning of the
reference set -- is M5's.

    uv run python predictor/eval/m7_jev_score_head.py trace/raw/<tag>/tool_calls.csv \
        --min-latency-ms 300 --history-min-ms 300
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import (
    add_common_args,
    balanced_window,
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
DEFAULT_PER_CLASS = 17
DEFAULT_MIN_HISTORY = 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, min_latency_default=DEFAULT_GATE_MS)
    ap.add_argument("--per-class", type=int, default=DEFAULT_PER_CLASS,
                    help="calls drawn from each class (default 17, so 51 in all)")
    ap.add_argument("--min-history", type=int, default=DEFAULT_MIN_HISTORY,
                    help="below this many matches, widen to the tool-name filter")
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
    cache = args.cache or args.table.parent / f"jev_m7_b{args.per_class}.jsonl"

    widened = 0

    def history_for(call):
        nonlocal widened
        narrow = recency_filter(preceding(call), call, by_head=True,
                                min_latency_ms=args.history_min_ms)
        if len(narrow) < args.min_history and not args.no_widen:
            widened += 1
            narrow = recency_filter(preceding(call), call, by_head=False,
                                    min_latency_ms=args.history_min_ms)
        return balanced_window(narrow, args.per_class)

    # The window is already the final selection, so nothing may be trimmed off
    # the front of it.
    window = args.per_class * 3
    print(f"\n  per-class={args.per_class} (window <= {window})  "
          f"history-min={args.history_min_ms:.0f}ms  model={args.model}  cache={cache}")
    answers = run_jev(test, history_for, window, cache, args.model,
                      args.concurrency, args.limit, args.history_min_ms,
                      "choice", args.print_request, variant=f"bal{args.per_class}")
    if widened:
        print(f"  widened to the tool-name filter for {widened} calls")

    records = [(a["predicted"], a["actual"]) for a in answers]
    summary = report(f"M7 Jev + balanced window, {args.per_class} per class", records)
    if args.out:
        save_results(args.out, summary, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
