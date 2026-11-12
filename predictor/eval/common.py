#!/usr/bin/env python3
"""Shared pieces for the tool-latency prediction experiments (M1, M2, M4, M5).

Each method lives in its own file and only supplies its grouping or filtering
rule; everything here is the part that must be identical across methods for
their numbers to be comparable.

Three decisions are worth stating, because they are not obvious:

* `write_stdin` is excluded. It polls a command that was already detached, so
  its latency is the `yield_time_ms` the model chose rather than anything about
  the work, and that time is already folded into the owning `exec_command`.
  Keeping it would double-count and hand every method a self-fulfilling target.

* Sessions are split with a seeded shuffle, not chronologically. The three
  collection phases drew different repo mixes, so the last 100 sessions are 37%
  sympy against 14% in the first 200, and four repos vanish from the test set
  entirely. A chronological split would measure that shift instead of the
  predictors.

* The replay stream is the training sessions in time order followed by the test
  sessions in time order. History-based methods therefore start warm, and a
  test call never sees a later one. This keeps M4/M5 on the same information
  M1/M2 get from fitting on the training set.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

Call = dict

# Class boundaries from the experiment design.
CLASSES = ("short", "medium", "long")
SHORT_MAX_MS = 1000.0
MEDIUM_MAX_MS = 5000.0

# A poll of an already-detached command, not a unit of work. See module docstring.
EXCLUDED_OPS = frozenset({"write_stdin"})

DEFAULT_N_TRAIN = 200
DEFAULT_SEED = 0


def classify(latency_ms: float) -> str:
    if latency_ms < SHORT_MAX_MS:
        return "short"
    if latency_ms < MEDIUM_MAX_MS:
        return "medium"
    return "long"


# --- data --------------------------------------------------------------------

def load_calls(path: Path) -> list[Call]:
    """Read tool_calls.csv into the stream order the agent actually produced.

    started_at_ms is absolute epoch milliseconds and the sessions ran serially,
    so sorting on it recovers one global sequence across all 300 sessions.
    """
    calls: list[Call] = []
    for r in csv.DictReader(path.open()):
        if r["op"] in EXCLUDED_OPS:
            continue
        calls.append({
            "instance_id": r["instance_id"],
            "repo": r["repo"],
            "call_idx": int(r["call_idx"]),
            "op": r["op"],
            "cmd": r["cmd"],
            "cmd_head": r["cmd_head"],
            "started_at_ms": float(r["started_at_ms"]),
            "latency_ms": float(r["total_wait_ms"]),
            "label": classify(float(r["total_wait_ms"])),
        })
    calls.sort(key=lambda c: (c["started_at_ms"], c["instance_id"], c["call_idx"]))
    return calls


def split_sessions(calls: Sequence[Call], n_train: int = DEFAULT_N_TRAIN,
                   seed: int = DEFAULT_SEED,
                   chronological: bool = False) -> tuple[list[Call], list[Call]]:
    """Split by session, never by call: calls inside one session repeat heavily."""
    first_seen: dict[str, float] = {}
    for c in calls:
        first_seen.setdefault(c["instance_id"], c["started_at_ms"])
    sessions = sorted(first_seen, key=lambda i: first_seen[i])
    if not chronological:
        random.Random(seed).shuffle(sessions)
    train_ids = set(sessions[:n_train])

    def in_time_order(ids: set[str]) -> list[Call]:
        return [c for c in calls if c["instance_id"] in ids]

    return in_time_order(train_ids), in_time_order(set(sessions[n_train:]))


def describe_split(train: Sequence[Call], test: Sequence[Call]) -> None:
    for name, part in (("train", train), ("test", test)):
        counts = Counter(c["label"] for c in part)
        n = len(part)
        mix = "  ".join(f"{k}={counts[k]} ({100 * counts[k] / n:.1f}%)" for k in CLASSES)
        print(f"  {name}: {len({c['instance_id'] for c in part})} sessions, {n} calls   {mix}")


# --- scoring -----------------------------------------------------------------

def report(method: str, records: Sequence[tuple[str, str]], detail: str = "") -> dict:
    """Print overall accuracy, per-class recall, and the confusion matrix.

    Accuracy alone cannot be read on its own here: the classes are roughly
    84/13/3, so predicting `short` for everything already scores about 84%.
    The per-class recalls are what separate the methods.
    """
    n = len(records)
    if not n:
        print(f"{method}: no predictions")
        return {}
    correct = sum(1 for p, a in records if p == a)
    actual = Counter(a for _, a in records)
    hit = Counter(a for p, a in records if p == a)
    floor = max(actual.values()) / n

    print(f"\n=== {method}{'  ' + detail if detail else ''}")
    print(f"  n = {n}   accuracy = {100 * correct / n:.1f}%   "
          f"(all-{actual.most_common(1)[0][0]} floor = {100 * floor:.1f}%)")
    print("  per-class recall:")
    for k in CLASSES:
        if actual[k]:
            print(f"    {k:<7} {hit[k]:>5}/{actual[k]:<5} = {100 * hit[k] / actual[k]:>5.1f}%")
        else:
            print(f"    {k:<7} (absent from test set)")

    print("  confusion (rows = actual, cols = predicted):")
    print("          " + "".join(f"{c:>9}" for c in CLASSES))
    matrix: dict[tuple[str, str], int] = Counter((a, p) for p, a in records)
    for a in CLASSES:
        row = "".join(f"{matrix[(a, p)]:>9}" for p in CLASSES)
        print(f"    {a:<6}{row}")

    return {
        "method": method,
        "n": n,
        "accuracy": correct / n,
        "floor": floor,
        "recall": {k: (hit[k] / actual[k] if actual[k] else None) for k in CLASSES},
        "support": {k: actual[k] for k in CLASSES},
    }


def save_results(path: Path, summary: dict, records: Sequence[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**summary, "predictions": list(records)}, indent=2))
    print(f"\n  wrote {path}")


# --- Jev (M4, M5) ------------------------------------------------------------

# A Choice's options are a mapping and the key is what comes back in `choice`,
# so the keys are the class names the rest of the code already uses.
#
# Each option states a fact about the state rather than describing a class, and
# the three differ only in the label they land on. Two earlier wordings said
# what the classes mean -- once as wall-clock bounds, once as the scope of the
# work -- and both put a prior in front of the model: the bounds asked it to
# estimate a duration for a machine it cannot see, and the scope descriptions
# made it answer how broad a command is, which does not track duration in the
# tail (a single xarray test file runs for 13s). Carrying no prior, these force
# the answer to come from the labelled calls in the state, which are measured on
# the machine that matters.
LATENCY_OPTIONS = {
    "short": "The calls in `recent_calls` that this command most closely "
             "resembles were observed to be short.",
    "medium": "The calls in `recent_calls` that this command most closely "
              "resembles were observed to be medium.",
    "long": "The calls in `recent_calls` that this command most closely "
            "resembles were observed to be long.",
}
# The same three sentences as a Score's ordered levels: level 0 is short, 1 is
# medium, 2 is long. M6/M7 ask with these so that the primitive is the only
# difference from M4/M5.
LATENCY_LEVELS = [LATENCY_OPTIONS[c] for c in CLASSES]

# Each class split into three, so a history entry says not just which class a
# call landed in but where inside it. A neighbour labelled `medium-3` sits
# against the long boundary and a `medium-1` does not, which is information the
# coarse label cannot carry. Upper edges in ms; the first bin starts at the gate.
FINE_EDGES_MS = [500, 700, 1000, 2300, 3600, 5000, 8000, 10000, float("inf")]
FINE_NAMES = ["short-1", "short-2", "short-3",
              "medium-1", "medium-2", "medium-3",
              "long-1", "long-2", "long-3"]
# Ordered levels for a Score. Each names the bin, so it matches the token in
# the history verbatim, and then places it inside its class.
FINE_PREFIX = (
    "The calls in `recent_calls` that this command most closely resembles "
    "were observed to be "
)
FINE_LEVELS = [FINE_PREFIX + tail for tail in (
    "`short-1`: short, and among the fastest of the short calls.",
    "`short-2`: short, in the middle of the short range.",
    "`short-3`: short, at the slow end, close to medium.",
    "`medium-1`: medium, at the fast end, just past short.",
    "`medium-2`: medium, in the middle of the medium range.",
    "`medium-3`: medium, at the slow end, close to long.",
    "`long-1`: long, at the fast end, just past medium.",
    "`long-2`: long, well past that boundary.",
    "`long-3`: long, the slowest calls of all.",
)]


def fine_label(latency_ms: float) -> str:
    for name, edge in zip(FINE_NAMES, FINE_EDGES_MS):
        if latency_ms < edge:
            return name
    return FINE_NAMES[-1]

QUESTION_INSTRUCTIONS = (
    "Which calls in `recent_calls` does the command in `call_to_predict` most "
    "closely resemble? Each entry records the latency that was actually observed "
    "when it ran on this machine. Answer with the latency those calls had."
)


def build_state(call: Call, history: Sequence[Call], window: int,
                fine: bool = False) -> dict:
    """The state Jev sees: the recent calls, then the call to predict.

    Only the fields the question needs. Repo and session id are deliberately
    left out so M4/M5 run on the same inputs M1/M2 use -- tool name, command,
    and observed latencies -- which is what makes the comparison meaningful.
    """
    recent = history[-window:]
    label = (lambda h: fine_label(h["latency_ms"])) if fine else (lambda h: h["label"])
    return {
        "recent_calls": [
            {"tool": h["op"], "command": h["cmd"], "observed_latency": label(h)}
            for h in recent
        ],
        "call_to_predict": {"tool": call["op"], "command": call["cmd"]},
    }


def question_digest(criteria=None) -> str:
    """Short fingerprint of the exact question being asked.

    The wording of the instructions and the options is part of the request, so
    it has to be part of the cache key: changing a criterion and reusing an
    answer given for different wording would be silently wrong.
    """
    payload = json.dumps([QUESTION_INSTRUCTIONS,
                          LATENCY_OPTIONS if criteria is None else criteria],
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:8]


def _cache_key(call: Call, window: int, digest: str, history_min_ms: float = 0.0,
               primitive: str = "choice", variant: str = "") -> str:
    """Identify an answer by what was sent: the call, window, question, history.

    With an unconditioned history the gate changes which calls are scored but
    never the state of a given call, so one run covers every gate. Conditioning
    the history on a threshold puts that threshold into the state, so it has to
    be part of the key and each threshold needs its own run.
    """
    key = f"{call['instance_id']}#{call['call_idx']}#{window}#{digest}"
    if history_min_ms > 0:
        key = f"{key}#h{int(history_min_ms)}"
    if variant:
        key = f"{key}#{variant}"
    # Choice keys stay unsuffixed so the answers already paid for still resolve.
    return key if primitive == "choice" else f"{key}#{primitive}"


def _load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    cache = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            cache[rec["key"]] = rec
    return cache


def run_jev(test: Sequence[Call], history_for: Callable[[Call], list[Call]],
            window: int, cache_path: Path, model: str = "jev-latest",
            concurrency: int = 8, limit: int | None = None,
            history_min_ms: float = 0.0, primitive: str = "choice",
            print_requests: int = 0, fine: bool = False,
            variant: str = "") -> list[dict]:
    """Ask Jev for one latency class per test call, with on-disk memoisation.

    Answers are cached by (session, call index, window) so a rerun after a
    crash, a change to the gate, or a change to the reporting code costs
    nothing. Delete the cache file to force fresh calls.
    """
    from typesafe_sdk import Choice, Score, TypeSafeClient

    if primitive not in ("choice", "score"):
        raise SystemExit("primitive must be 'choice' or 'score'")
    if fine and primitive != "score":
        raise SystemExit("the nine fine levels are ordered, so they need a Score")
    criteria = FINE_LEVELS if fine else (
        LATENCY_LEVELS if primitive == "score" else LATENCY_OPTIONS)
    digest = question_digest(criteria)

    if limit:
        test = test[:limit]
    cache = _load_cache(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Every request is written out as it is sent, so any answer can be traced
    # back to the exact state that produced it without paying for it again.
    log_path = cache_path.with_suffix(".requests.jsonl")
    todo = [c for c in test
            if _cache_key(c, window, digest, history_min_ms, primitive, variant) not in cache]
    print(f"  question {digest}: {len(test)} test calls, "
          f"{len(test) - len(todo)} cached, {len(todo)} to request")
    if todo:
        print(f"  requests logged to {cache_path.with_suffix('.requests.jsonl')}")

    if todo:
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise SystemExit("TYPESAFE_API_KEY is not set in the environment")
        lock = threading.Lock()
        done = 0
        left_to_print = print_requests
        with (TypeSafeClient(model=model) as client, cache_path.open("a") as sink,
              log_path.open("a") as reqlog):
            def ask(call: Call) -> None:
                nonlocal done, left_to_print
                state = build_state(call, history_for(call), window, fine)
                if primitive == "choice":
                    question = Choice(instructions=QUESTION_INSTRUCTIONS,
                                      criteria=criteria)
                else:
                    question = Score(instructions=QUESTION_INSTRUCTIONS,
                                     criteria=criteria)
                wire = {"type": primitive, "instructions": QUESTION_INSTRUCTIONS,
                        "criteria": criteria}
                request = {"key": _cache_key(call, window, digest, history_min_ms,
                                             primitive, variant),
                           "instance_id": call["instance_id"],
                           "call_idx": call["call_idx"],
                           "model": model, "state": state,
                           "questions": {"latency": wire}}
                with lock:
                    reqlog.write(json.dumps(request, ensure_ascii=False) + "\n")
                    reqlog.flush()
                    if left_to_print > 0:
                        left_to_print -= 1
                        print("--- request sent to Jev "
                              f"({call['instance_id']} #{call['call_idx']}) ---")
                        print(json.dumps(request, indent=2, ensure_ascii=False))
                        print("--- end of request ---")
                answer = client.system_one(
                    state=state, questions={"latency": question},
                ).answers["latency"]
                # Choice keys probabilities by option name, Score by level
                # index; both come back as one probability per class, so order
                # them by CLASSES and everything downstream is the same.
                raw = answer.probabilities
                levels = ([float(raw.get(c, 0.0)) for c in CLASSES]
                          if primitive == "choice" else
                          [float(raw[i]) for i in sorted(raw)])
                # With three levels per class the probability of a class is
                # spread over its three bins, so the class has to be read off
                # the summed probability. Taking the argmax over nine levels
                # instead would pick a class that merely has the single
                # tallest bin, which is a different and wrong estimator.
                n_per = len(levels) // len(CLASSES)
                probs = ([sum(levels[i * n_per:(i + 1) * n_per]) for i in range(len(CLASSES))]
                         if fine else levels)
                # The probability-weighted position, rescaled so that it always
                # runs 0-2 whatever the number of levels.
                position = (sum(i * p for i, p in enumerate(levels))
                            * (len(CLASSES) - 1) / (len(levels) - 1))
                rec = {
                    "key": _cache_key(call, window, digest, history_min_ms, primitive, variant),
                    "instance_id": call["instance_id"],
                    "call_idx": call["call_idx"],
                    # The class the model puts most probability on.
                    "predicted": CLASSES[max(range(len(probs)), key=probs.__getitem__)],
                    "actual": call["label"],
                    "position": position,
                    "confidence": answer.confidence,
                    "probabilities": probs,
                    **({"probabilities_fine": levels} if fine else {}),
                    "history_size": min(len(history_for(call)), window),
                }
                with lock:
                    sink.write(json.dumps(rec) + "\n")
                    sink.flush()
                    cache[rec["key"]] = rec
                    done += 1
                    if done % 100 == 0 or done == len(todo):
                        print(f"    {done}/{len(todo)}")

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                list(pool.map(ask, todo))

    return [cache[_cache_key(c, window, digest, history_min_ms, primitive, variant)] for c in test
            if _cache_key(c, window, digest, history_min_ms, primitive, variant) in cache]


def recency_filter(history: Sequence[Call], call: Call, by_head: bool,
                   min_latency_ms: float = 0.0) -> list[Call]:
    """Calls sharing the pending call's tool name, optionally its first command too.

    The first command only exists for exec_command, so every other tool falls
    back to matching on the tool name alone -- the rule M2 and M5 share.

    `min_latency_ms` conditions the reference set the same way the gate
    conditions the calls being predicted. Without it the two populations do not
    match: 96.1% of all `sed` calls are short, but only 60.8% of the `sed` calls
    that survive 300ms are, so an unconditioned history argues for `short` on
    exactly the calls the gate selects.
    """
    pool = history if min_latency_ms <= 0 else [
        h for h in history if h["latency_ms"] > min_latency_ms]
    same_tool = [h for h in pool if h["op"] == call["op"]]
    if not by_head or call["op"] != "exec_command":
        return same_tool
    return [h for h in same_tool if h["cmd_head"] == call["cmd_head"]]


def balanced_window(history: Sequence[Call], per_class: int) -> list[Call]:
    """Take the most recent `per_class` calls of each class, then order by time.

    A recency window inherits the workload's class mix, so roughly five in six
    of its entries are short and the model is handed that prior before it has
    looked at the command. Taking the same number from each class removes the
    prior, leaving only the resemblance between commands to decide the answer.
    The result is re-sorted by time so the window still reads as a history.
    """
    picked: list[Call] = []
    for cls in CLASSES:
        picked += [h for h in history if h["label"] == cls][-per_class:]
    picked.sort(key=lambda h: h["started_at_ms"])
    return picked


def build_history_index(train: Sequence[Call], test: Sequence[Call]) -> Callable[[Call], list[Call]]:
    """Return a lookup giving every test call the stream that preceded it.

    The stream is the training sessions followed by the test sessions, both in
    time order, so a test call sees all of training plus the test calls already
    replayed -- and never a later one.
    """
    stream = list(train) + list(test)
    position = {(c["instance_id"], c["call_idx"]): i for i, c in enumerate(stream)}

    def history_for(call: Call) -> list[Call]:
        return stream[:position[(call["instance_id"], call["call_idx"])]]

    return history_for


def add_common_args(parser, min_latency_default: float = 0.0) -> None:
    parser.add_argument("table", type=Path, help="tool_calls.csv from analyze_trace.py")
    parser.add_argument("--n-train", type=int, default=DEFAULT_N_TRAIN,
                        help="sessions in the training set (default 200 of 300)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="seed for the session shuffle")
    parser.add_argument("--chronological", action="store_true",
                        help="split by time instead of shuffling; see module docstring")
    parser.add_argument("--min-latency-ms", type=float, default=min_latency_default,
                        help=f"only predict calls still running at this age "
                             f"(default {min_latency_default:.0f}ms)")
    parser.add_argument("--history-min-ms", type=float, default=0.0,
                        help="drop calls faster than this from the reference set "
                             "(medians for M1/M2, the window for M4/M5), so it is "
                             "conditioned the same way the gate conditions the "
                             "calls being predicted")
    parser.add_argument("--print-request", type=int, default=0, metavar="N",
                        help="dump the first N requests, exactly as sent")
    parser.add_argument("--out", type=Path, default=None, help="write a JSON summary here")


def apply_gate(test: Sequence[Call], min_latency_ms: float) -> list[Call]:
    """Keep only the calls a scheduler would still be waiting on at that age.

    Reading the recorded latency to decide this is not a leak. The gate is a
    wall-clock wait: at t = min_latency_ms the call either has returned, in
    which case it was short and there was nothing worth deciding, or it has
    not, which is exactly what `latency_ms > min_latency_ms` encodes. The
    predictor still learns nothing about how much longer it will run.

    The point is where the decision pays. Keeping or evicting a KV cache for a
    call that ends in 80ms saves nothing either way; the calls worth spending a
    prediction on are the ones already proven not to be instant.
    """
    if min_latency_ms <= 0:
        return list(test)
    return [c for c in test if c["latency_ms"] > min_latency_ms]


def prepare(args) -> tuple[list[Call], list[Call], list[Call]]:
    """Return (train, calls to predict, every test call).

    The third value is the full test set regardless of the gate. History-based
    methods must replay all of it: in deployment every call still runs and its
    latency is still observed, and only the decision to spend a prediction is
    gated. Building the stream from the gated subset would silently change the
    state behind an unchanged cache key.
    """
    calls = load_calls(args.table)
    train, test = split_sessions(calls, args.n_train, args.seed, args.chronological)
    print(f"=== {len(calls)} calls over {len({c['instance_id'] for c in calls})} sessions "
          f"({'chronological' if args.chronological else f'shuffled seed={args.seed}'} split)")
    describe_split(train, test)

    gate = getattr(args, "min_latency_ms", 0.0)
    if gate > 0:
        gated = apply_gate(test, gate)
        counts = Counter(c["label"] for c in gated)
        mix = "  ".join(f"{k}={counts[k]} ({100 * counts[k] / len(gated):.1f}%)" for k in CLASSES)
        print(f"  gate: predicting only calls still running at {gate:.0f}ms -> "
              f"{len(gated)}/{len(test)} test calls ({100 * len(gated) / len(test):.0f}%)")
        print(f"        {mix}")
        return train, gated, test
    return train, test, test
