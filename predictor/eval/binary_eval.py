#!/usr/bin/env python3
"""Score the same runs again with medium and long merged into one class.

Nothing is re-asked and nothing is re-decided: the Jev answers come from the
caches the three-class runs already wrote, and each method keeps the class it
already picked -- the one with the highest probability -- which is then mapped
through the 1s boundary. M1/M2 are re-fitted locally and their median is mapped
the same way.

    uv run python predictor/eval/binary_eval.py trace/raw/<tag>/tool_calls.csv \
        --min-latency-ms 300 --history-min-ms 300
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from common import SHORT_MAX_MS, add_common_args, prepare

import m2_head_median as m2


def binary(label_or_ms) -> str:
    if isinstance(label_or_ms, str):
        return "short" if label_or_ms == "short" else "long"
    return "short" if label_or_ms < SHORT_MAX_MS else "long"


def row(name: str, records: list[tuple[str, str]]) -> str:
    n = len(records)
    acc = sum(1 for p, a in records if p == a) / n
    out = {}
    for cls in ("short", "long"):
        tot = sum(1 for _, a in records if a == cls)
        out[cls] = sum(1 for p, a in records if a == cls and p == cls) / tot if tot else 0.0
    n_short = sum(1 for _, a in records if a == "short")
    n_long = n - n_short
    fe = sum(1 for p, a in records if a == "short" and p == "long") / n_short if n_short else 0.0
    fk = sum(1 for p, a in records if a == "long" and p == "short") / n_long if n_long else 0.0
    return (f"| {name} | {acc:.1%} | {out['short']:.1%} | {out['long']:.1%} "
            f"| {fe:.1%} | {fk:.1%} |")


def jev_records(cache: Path, suffix: str, test) -> list[tuple[str, str]] | None:
    """Replay a cache onto the test calls, merging the two slow classes.

    `predicted` is the class that won on probability in the three-class run, so
    reading it here keeps the two scorings on exactly the same decisions.
    """
    if not cache.exists():
        return None
    answers = {}
    for line in cache.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["key"].endswith(suffix):
            answers[(r["instance_id"], r["call_idx"])] = r
    records = []
    for c in test:
        r = answers.get((c["instance_id"], c["call_idx"]))
        if r is None:
            return None
        records.append((binary(r["predicted"]), binary(c["label"])))
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--digest", default="04328738", help="question wording to score")
    ap.add_argument("--window", type=int, default=50)
    args = ap.parse_args()

    train, test, _ = prepare(args)
    if args.history_min_ms > 0:
        train = [c for c in train if c["latency_ms"] > args.history_min_ms]

    by_tool = defaultdict(list)
    for c in train:
        by_tool[c["op"]].append(c["latency_ms"])
    tool_med = {t: statistics.median(v) for t, v in by_tool.items()}
    fallback = statistics.median([c["latency_ms"] for c in train])
    head_med, _, _ = m2.fit(train, 5)

    n_short = sum(1 for c in test if c["label"] == "short")
    print(f"\nn = {len(test)}, short {n_short} / long {len(test) - n_short}, "
          f"majority floor {max(n_short, len(test) - n_short) / len(test):.1%}\n")
    print("| method | accuracy | short | long | false-evict | false-keep |")
    print("|---|---|---|---|---|---|")

    print(row("M1 tool median",
              [(binary(tool_med.get(c["op"], fallback)), binary(c["label"])) for c in test]))
    print(row("M2 + first command",
              [(binary(head_med.get(m2.group_key(c), tool_med.get(c["op"], fallback))),
                binary(c["label"])) for c in test]))

    h = f"#h300" if args.history_min_ms > 0 else ""
    for name, cache, suffix in (
        ("M4 Jev, tool history", f"jev_m4_w{args.window}.jsonl",
         f"#{args.window}#{args.digest}{h}"),
        ("M5 Jev, + command history", f"jev_m5_w{args.window}.jsonl",
         f"#{args.window}#{args.digest}{h}"),
        ("M7 Jev, balanced window", "jev_m7_b17.jsonl",
         f"#51#{args.digest}{h}#bal17"),
    ):
        records = jev_records(args.table.parent / cache, suffix, test)
        print(row(name, records) if records else f"| {name} | (no cached answers) |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
