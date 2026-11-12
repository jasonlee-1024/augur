"""M6 -- M4 asked as a Score instead of a Choice.

Everything else is held fixed: the same stream, the same window filtered by
tool name, the same state, the same instructions, the same three sentences as
levels. Level 0 is short, 1 is medium, 2 is long.

The difference being measured is how the answer is reached. A Score judges each
level on its own against the state; a Choice makes the options compete for
probability. M4 against M6 is that difference and nothing else.

    uv run python predictor/eval/m6_jev_score.py trace/raw/<tag>/tool_calls.csv \
        --min-latency-ms 300 --history-min-ms 300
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
    cache = args.cache or args.table.parent / f"jev_m6_w{args.window}.jsonl"

    def history_for(call):
        return recency_filter(preceding(call), call, by_head=False,
                              min_latency_ms=args.history_min_ms)

    print(f"\n  window={args.window}  history-min={args.history_min_ms:.0f}ms  "
          f"primitive=score  model={args.model}  cache={cache}")
    answers = run_jev(test, history_for, args.window, cache, args.model,
                      args.concurrency, args.limit, args.history_min_ms,
                      "score", args.print_request)

    records = [(a["predicted"], a["actual"]) for a in answers]
    summary = report(f"M6 Jev + {args.window} recent same-tool calls", records)
    if args.out:
        save_results(args.out, summary, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
