#!/usr/bin/env python3
"""Predict SWE-bench Verified task difficulty from the issue text with Jev.

Implements augur/difficulty_prediction.md. One request per task carries the
state (`repo`, `issue`) and all eleven questions; code turns the answers into a
difficulty score with fixed weights and compares it to the human annotation.

    uv run python predictor/eval/difficulty_jev.py --n 300 --seed 0

Every request and answer is appended to JSONL, so a rerun only pays for tasks
not answered yet, and the weights can change without calling Jev again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "swebench_verified.jsonl"
OUT_DIR = HERE / "results" / "difficulty"

HF_ROWS = ("https://datasets-server.huggingface.co/rows?dataset=princeton-nlp/"
           "SWE-bench_Verified&config=default&split=test&offset={off}&length={n}")

# Human labels, ordered easy -> hard.
HUMAN_LEVELS = ["<15 min fix", "15 min - 1 hour", "1-4 hours", ">4 hours"]

# --- Questions (all wording lives here) ---------------------------------------

TASK_KIND = {
    "fix_bug": "Existing behavior is wrong: a crash, an exception, or incorrect output.",
    "add_feature": "Add a capability, option, or argument that does not exist yet.",
    "change_behavior": "Behavior works as designed, but the issue asks for a different "
                       "design, e.g., a deprecation or an API change.",
    "fix_message_or_docs": "Only an error message, warning, docstring, or text output "
                           "needs to change.",
}

NOULS = {
    "has_reproducer": (
        "Does `issue` include code that reproduces the problem?",
        "`issue` includes a snippet that, when run, shows the problem.",
        "The problem is described only in prose.",
    ),
    "has_error_text": (
        "Does `issue` include an error message or traceback?",
        "`issue` quotes the exact text of an exception, error, or traceback.",
        "No error text is quoted; `issue` describes wrong behavior.",
    ),
    "states_expected": (
        "Does `issue` state what the correct behavior or output should be?",
        "The expected result is written out.",
        "`issue` says what is wrong but not what is right.",
    ),
    "names_location": (
        "Does `issue` name the function, class, or file that needs to change?",
        "A specific code location in the repository is named.",
        "Only the symptom is described; the location must be found.",
    ),
    "proposes_fix": (
        "Does `issue` describe or include a proposed fix?",
        "`issue` contains a patch, a code change, or a specific change in words.",
        "`issue` reports the problem without suggesting how to fix it.",
    ),
    "multi_function": (
        "Does fixing `issue` require changes to more than one function or class?",
        "The fix spans several functions, classes, or call sites.",
        "A change in one function or class is enough.",
    ),
    "fix_left_open": (
        "Does `issue` leave open how the behavior should be changed?",
        "Several fixes are reasonable and `issue` does not choose between them.",
        "`issue` makes clear what the fixed behavior must be.",
    ),
}

SCORES = {
    "scope": (
        "How large is the code change needed to resolve `issue`?",
        ["A single line or expression changes.",
         "The body of one function changes.",
         "Several functions in the same file change.",
         "Several files change."],
    ),
    "domain": (
        "How specialized is the knowledge needed to fix `issue` in `repo`?",
        ["General Python knowledge is enough.",
         "Requires knowing how this library's public API is used.",
         "Requires knowing this library's internals, e.g., the ORM query compiler "
         "or the plotting backend.",
         "Requires domain expertise beyond programming, e.g., symbolic math, "
         "numerical methods, or astronomy units."],
    ),
    "reasoning": (
        "How much reasoning does fixing `issue` take once the right code is found?",
        ["The fix is stated or obvious from the issue.",
         "One or two steps of simple logic.",
         "The cause must be traced through several calls before it can be fixed.",
         "Requires designing an algorithm or reasoning about many interacting cases."],
    ),
}

TASK_KIND_INSTRUCTIONS = "What does `issue` ask the developer to do?"

# --- Weights (doc: Scoring) ----------------------------------------------------

KIND_WEIGHTS = {"fix_bug": 1, "add_feature": 3, "change_behavior": 3,
                "fix_message_or_docs": 1}
NOUL_WEIGHTS = {"has_reproducer": -1, "has_error_text": -1, "states_expected": -1,
                "names_location": -2, "proposes_fix": -2, "multi_function": 3,
                "fix_left_open": 2}
SCORE_WEIGHTS = {"scope": 1, "domain": 1, "reasoning": 1}


def wire_questions() -> dict:
    """The questions exactly as sent, in plain JSON (for logging and the digest)."""
    q = {"task_kind": {"type": "choice", "instructions": TASK_KIND_INSTRUCTIONS,
                       "criteria": TASK_KIND}}
    for name, (text, true, false) in NOULS.items():
        q[name] = {"type": "noul", "instructions": text,
                   "criteria": {"true": true, "false": false}}
    for name, (text, levels) in SCORES.items():
        q[name] = {"type": "score", "instructions": text, "criteria": levels}
    return q


def sdk_questions(wire: dict) -> dict:
    from typesafe_sdk import Choice, Noul, Score
    kinds = {"choice": Choice, "noul": Noul, "score": Score}
    return {name: kinds[q["type"]](instructions=q["instructions"], criteria=q["criteria"])
            for name, q in wire.items()}


def digest(wire: dict) -> str:
    return hashlib.sha256(json.dumps(wire, sort_keys=True).encode()).hexdigest()[:8]


# --- Data ----------------------------------------------------------------------

VERIFIED_SIZE = 500


def load_tasks(n: int, seed: int | None, rest: bool = False) -> list[dict]:
    """n tasks of SWE-bench Verified, cached locally.

    With a seed, a uniform random sample (sorted by instance id); the dataset is
    ordered by repository, so its first n tasks are mostly Django. Without one,
    the first n in dataset order. With rest=True, the tasks NOT in that sample
    (sorted by instance id), i.e. a held-out set.
    """
    rows: list[dict] = []
    if DATA.exists():
        rows = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    if len(rows) < VERIFIED_SIZE:
        rows = []
        for off in range(0, VERIFIED_SIZE, 100):
            url = HF_ROWS.format(off=off, n=100)
            with urllib.request.urlopen(url, timeout=60) as r:
                page = json.load(r)["rows"]
            rows += [{k: p["row"][k] for k in
                      ("instance_id", "repo", "problem_statement", "difficulty")}
                     for p in page]
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if seed is None:
        picked = rows[:n]
    else:
        import random
        picked = random.Random(seed).sample(rows, n)
    if rest:
        ids = {r["instance_id"] for r in picked}
        picked = [r for r in rows if r["instance_id"] not in ids]
    return sorted(picked, key=lambda r: r["instance_id"])


# --- Features computed in code ---------------------------------------------------

TRACEBACK = re.compile(r"Traceback \(most recent call last\)")


def code_features(issue: str) -> dict:
    return {
        "approx_tokens": round(len(issue) / 4),
        "code_blocks": issue.count("```") // 2,
        "has_traceback": bool(TRACEBACK.search(issue)),
    }


# --- Scoring ----------------------------------------------------------------------

def difficulty(ans: dict) -> float:
    """Weighted sum over probabilities; Score levels are read as 1-4."""
    total = sum(p * KIND_WEIGHTS[k] for k, p in ans["task_kind"]["probabilities"].items())
    total += sum(w * ans[k]["noul"] for k, w in NOUL_WEIGHTS.items())
    total += sum(w * (ans[k]["score"] + 1) for k, w in SCORE_WEIGHTS.items())
    return total


# --- Jev ---------------------------------------------------------------------------

def ask(client, state: dict, questions: dict, retries: int = 3) -> dict:
    last = None
    for attempt in range(retries):
        try:
            resp = client.system_one(state=state, questions=questions)
            return {name: a.model_dump(mode="json") for name, a in resp.answers.items()}
        except Exception as e:  # surfaced as an error record, never as an answer
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{type(last).__name__}: {last}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300, help="number of tasks (default 300)")
    ap.add_argument("--seed", type=int, default=0,
                    help="random-sample seed (default 0); pass -1 for the first N in dataset order")
    ap.add_argument("--rest", action="store_true",
                    help="use the tasks NOT in the sample (held-out set)")
    ap.add_argument("--model", default="jev-1.14.0")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    wire = wire_questions()
    dig = digest(wire)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    answers_path = OUT_DIR / f"answers_{dig}.jsonl"
    requests_path = OUT_DIR / f"requests_{dig}.jsonl"
    errors_path = OUT_DIR / f"errors_{dig}.jsonl"
    first_path = OUT_DIR / f"first_request_{dig}.json"

    tasks = load_tasks(args.n, None if args.seed < 0 else args.seed, args.rest)
    print("repos:", dict(sorted(__import__("collections").Counter(
        t["repo"] for t in tasks).items(), key=lambda kv: -kv[1])))
    done = {}
    if answers_path.exists():
        for line in answers_path.read_text().splitlines():
            rec = json.loads(line)
            if rec["model"] == args.model:
                done[rec["instance_id"]] = rec
    todo = [t for t in tasks if t["instance_id"] not in done]
    print(f"questions {dig}, model {args.model}: {len(tasks)} tasks, "
          f"{len(tasks) - len(todo)} cached, {len(todo)} to request")

    if todo:
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise SystemExit("TYPESAFE_API_KEY is not set")
        from typesafe_sdk import TypeSafeClient
        questions = sdk_questions(wire)
        lock = threading.Lock()
        first_written = first_path.exists()

        with (TypeSafeClient(model=args.model) as client,
              answers_path.open("a") as ans_f, requests_path.open("a") as req_f,
              errors_path.open("a") as err_f):

            def run(task: dict) -> None:
                nonlocal first_written
                state = {"repo": task["repo"], "issue": task["problem_statement"]}
                request = {"instance_id": task["instance_id"], "model": args.model,
                           "state": state, "questions": wire}
                with lock:
                    req_f.write(json.dumps(request, ensure_ascii=False) + "\n")
                    req_f.flush()
                    if not first_written:
                        first_path.write_text(json.dumps(request, indent=2,
                                                         ensure_ascii=False))
                        first_written = True
                try:
                    raw = ask(client, state, questions)
                except RuntimeError as e:
                    with lock:
                        err_f.write(json.dumps({"instance_id": task["instance_id"],
                                                "error": str(e)}) + "\n")
                        err_f.flush()
                    print(f"  ERROR {task['instance_id']}: {e}", file=sys.stderr)
                    return
                rec = {"instance_id": task["instance_id"], "model": args.model,
                       "questions_digest": dig, "answers": raw}
                with lock:
                    ans_f.write(json.dumps(rec) + "\n")
                    ans_f.flush()
                    done[task["instance_id"]] = rec

            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                list(pool.map(run, todo))
        print(f"requests -> {requests_path}\nfirst request -> {first_path}")

    # --- Report ---
    rows = []
    for t in tasks:
        rec = done.get(t["instance_id"])
        if not rec:
            continue
        a = rec["answers"]
        rows.append({
            "instance_id": t["instance_id"],
            "human": t["difficulty"],
            "difficulty": difficulty(a),
            "kind": a["task_kind"]["choice"],
            **{k: a[k]["noul"] for k in NOULS},
            **{k: a[k]["score"] + 1 for k in SCORES},
            **code_features(t["problem_statement"]),
        })
    if not rows:
        return 1

    short = {"has_reproducer": "repro", "has_error_text": "err", "states_expected": "expct",
             "names_location": "loc", "proposes_fix": "fix", "multi_function": "multi",
             "fix_left_open": "open"}
    head = (f"{'instance':34} {'human':16} {'diff':>5} {'kind':19} "
            + " ".join(f"{short[k]:>5}" for k in NOULS)
            + f" {'scope':>5} {'dom':>4} {'reas':>4} {'tok':>5}")
    print("\n" + head + "\n" + "-" * len(head))
    for r in sorted(rows, key=lambda r: r["difficulty"]):
        print(f"{r['instance_id'][:34]:34} {r['human']:16} {r['difficulty']:5.2f} "
              f"{r['kind']:19} " + " ".join(f"{r[k]:5.2f}" for k in NOULS)
              + f" {r['scope']:5.2f} {r['domain']:4.1f} {r['reasoning']:4.1f}"
              f" {r['approx_tokens']:5d}")

    if len(rows) >= 20:
        from scipy.stats import spearmanr
        human = [HUMAN_LEVELS.index(r["human"]) for r in rows]
        rho, p = spearmanr([r["difficulty"] for r in rows], human)
        base, _ = spearmanr([r["approx_tokens"] for r in rows], human)
        print(f"\nSpearman(difficulty, human) = {rho:.3f} (p={p:.3g}); "
              f"prompt-length baseline = {base:.3f}; n={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
