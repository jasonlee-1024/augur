#!/usr/bin/env python3
"""Write one real M4/M5 request to a markdown file, exactly as the code sends it.

The request is rebuilt from the trace rather than transcribed, so the file
cannot drift from what the experiment actually asks. The cached answer for the
same call is included when there is one.

    uv run python predictor/eval/dump_request.py trace/raw/<tag>/tool_calls.csv \
        --out ../jev_request.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    CLASSES,
    LATENCY_OPTIONS,
    QUESTION_INSTRUCTIONS,
    build_history_index,
    build_state,
    load_calls,
    recency_filter,
    split_sessions,
)

DEFAULT_WINDOW = 50


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--method", choices=("m4", "m5"), default="m5")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--instance", default=None, help="pick this session (default: first long call)")
    ap.add_argument("--call-idx", type=int, default=None)
    args = ap.parse_args()

    calls = load_calls(args.table)
    train, test = split_sessions(calls)
    preceding = build_history_index(train, test)

    if args.instance:
        call = next(c for c in test if c["instance_id"] == args.instance
                    and (args.call_idx is None or c["call_idx"] == args.call_idx))
    else:
        call = next(c for c in test if c["label"] == "long" and c["op"] == "exec_command")

    by_head = args.method == "m5"
    history = recency_filter(preceding(call), call, by_head=by_head)
    state = build_state(call, history, args.window)
    request = {
        "model": "jev-latest",
        "state": state,
        "questions": {"latency": {"type": "choice",
                                  "instructions": QUESTION_INSTRUCTIONS,
                                  "criteria": LATENCY_OPTIONS}},
    }
    body = json.dumps(request, indent=2, ensure_ascii=False)

    cache = args.table.parent / f"jev_{args.method}_w{args.window}.jsonl"
    answered = ""
    if cache.exists():
        for line in cache.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if (r["instance_id"], r["call_idx"]) == (call["instance_id"], call["call_idx"]):
                probs = ", ".join(f"{c} {p}" for c, p in zip(CLASSES, r["probabilities"]))
                answered = (f"| Jev answered | `{r['predicted']}` — {probs}, "
                            f"confidence {r['confidence']} |\n")
                break

    mix = {}
    for h in state["recent_calls"]:
        mix[h["observed_latency"]] = mix.get(h["observed_latency"], 0) + 1
    label_mix = ", ".join(f"{v} {k}" for k, v in sorted(mix.items()))
    filter_note = ("the tool name and the first command"
                   if by_head else "the tool name")

    doc = f"""# Jev request — exactly what {args.method.upper()} sends

One complete, unmodified request, rebuilt from the trace by
`predictor/eval/dump_request.py`. Copy the JSON into the Playground or POST it
as-is.

There is no system prompt and no free text beyond `instructions`: a request is
the `state` plus the typed question below, and nothing else.

## The question

```
type         choice
instructions {QUESTION_INSTRUCTIONS}
criteria     (a mapping; the key is what comes back in `choice`)
  short   {LATENCY_OPTIONS["short"]}
  medium  {LATENCY_OPTIONS["medium"]}
  long    {LATENCY_OPTIONS["long"]}
```

M4 and M5 send an identical question. They differ only in how `recent_calls` is
filtered: M4 takes the recent calls sharing the tool name, M5 narrows that to
calls sharing the first command as well. This request is {args.method.upper()}, so the window
holds calls sharing {filter_note}.

The answer carries `choice` (the winning key), `probabilities` (one per option)
and `confidence`. The code predicts the class with the highest probability and
keeps the probability-weighted position, `0*p_short + 1*p_medium + 2*p_long`,
for threshold sweeps.

## The state

```json
{{
  "recent_calls": [
    {{"tool": "...", "command": "...", "observed_latency": "short|medium|long"}}
  ],
  "call_to_predict": {{"tool": "...", "command": "..."}}
}}
```

`recent_calls` is the most recent {args.window} matching calls in stream order, oldest
first, each labelled with the latency that was actually observed when it ran.
Repo, session id and timestamps are deliberately absent, so M4/M5 run on the
same inputs the M1/M2 lookups use — tool name, command, and observed latencies.

## This sample

| | |
|---|---|
| instance | `{call["instance_id"]}` |
| repo | `{call["repo"]}` |
| call index in session | {call["call_idx"]} |
| measured latency | **{call["latency_ms"]:.0f}ms** → class `{call["label"]}` |
| history window | {len(state["recent_calls"])} calls, labelled {label_mix} |
{answered}
## Run it

Save the JSON below as `request.json`.

```bash
curl -s https://api.typesafe.ai/v1/systemone \\
  -H "Authorization: Bearer $TYPESAFE_API_KEY" \\
  -H 'Content-Type: application/json' \\
  -d @request.json | jq .
```

```python
import json
from typesafe_sdk import Choice, TypeSafeClient

req = json.load(open("request.json"))
q = req["questions"]["latency"]
with TypeSafeClient(model="jev-latest") as c:
    a = c.system_one(
        state=req["state"],
        questions={{"latency": Choice(instructions=q["instructions"], criteria=q["criteria"])}},
    ).answers["latency"]
    print(a.choice, a.confidence, a.probabilities)
```

## Full request

```json
{body}
```
"""
    args.out.write_text(doc)
    print(f"wrote {args.out}  ({len(doc)} chars, {len(state['recent_calls'])} history calls)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
