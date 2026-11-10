#!/usr/bin/env python3
"""Drive Codex over SWE-bench instances, emitting predictions and a trace index.

The index is what lets us join three sources later: SWE-bench results (by
instance_id), TraceLab's extracted Codex rounds (by session file) and SGLang's
server-side metrics (by wall-clock window). Losing it makes the trace unusable,
so it is written incrementally alongside the predictions.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

CODEX_SESSIONS = Path.home() / ".codex" / "sessions"

PROMPT = """\
You are fixing a bug in this repository. Resolve the following issue by editing
the source. Do not modify tests. Do not commit.

<issue>
{problem_statement}
</issue>
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sessions() -> set[Path]:
    return set(CODEX_SESSIONS.rglob("*.jsonl")) if CODEX_SESSIONS.exists() else set()


def git(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def checkout(repo: str, base_commit: str, dest: Path) -> None:
    """Fetch just the one commit we need; a full clone of e.g. django is minutes."""
    dest.mkdir(parents=True)
    git("init", "-q", cwd=dest)
    git("remote", "add", "origin", f"https://github.com/{repo}.git", cwd=dest)
    fetch = git("fetch", "-q", "--depth", "1", "origin", base_commit, cwd=dest)
    if fetch.returncode != 0:
        raise RuntimeError(f"fetch {repo}@{base_commit} failed: {fetch.stderr.strip()}")
    git("checkout", "-q", "FETCH_HEAD", cwd=dest)


def collect_patch(repo_dir: Path) -> str:
    git("add", "-A", cwd=repo_dir)
    return git("diff", "--cached", cwd=repo_dir).stdout


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {json.loads(line)["instance_id"] for line in f if line.strip()}


def append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def run_instance(inst: dict, args: argparse.Namespace) -> tuple[dict, dict]:
    instance_id = inst["instance_id"]
    repo_dir = Path(args.workdir) / instance_id
    if repo_dir.exists():
        shutil.rmtree(repo_dir)

    before = sessions()
    started_at, t0 = now(), time.monotonic()
    error = None
    patch = ""

    cmd = [args.codex_bin, "exec", "--sandbox", args.sandbox]
    if args.model:
        cmd += ["--model", args.model]
    if args.reasoning_effort:
        cmd += ["-c", f'model_reasoning_effort="{args.reasoning_effort}"']
    cmd += args.codex_arg + [PROMPT.format(**inst)]

    try:
        checkout(inst["repo"], inst["base_commit"], repo_dir)
        proc = subprocess.run(
            cmd,
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=args.timeout,
        )
        if proc.returncode != 0:
            error = f"codex exit {proc.returncode}: {proc.stderr.strip()[-500:]}"
        patch = collect_patch(repo_dir)
    except subprocess.TimeoutExpired:
        error = f"timeout after {args.timeout}s"
        patch = collect_patch(repo_dir) if repo_dir.exists() else ""
    except Exception as exc:  # noqa: BLE001 - one bad instance must not kill the run
        error = f"{type(exc).__name__}: {exc}"

    ended_at, elapsed = now(), time.monotonic() - t0
    new_sessions = sorted(str(p) for p in sessions() - before)

    prediction = {
        "instance_id": instance_id,
        "model_name_or_path": args.model_name,
        "model_patch": patch,
    }
    index = {
        "instance_id": instance_id,
        "repo": inst["repo"],
        "base_commit": inst["base_commit"],
        "session_files": new_sessions,
        "started_at": started_at,
        "ended_at": ended_at,
        "elapsed_s": round(elapsed, 3),
        "patch_bytes": len(patch),
        "error": error,
        "run_id": args.run_id,
        "model_name": args.model_name,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "sandbox": args.sandbox,
        "codex_cmd": cmd[:-1],
        "env_mode": args.env_mode,
        "concurrency": 1,
        "notes": args.notes,
    }

    if not args.keep_repos:
        shutil.rmtree(repo_dir, ignore_errors=True)
    return prediction, index


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="princeton-nlp/SWE-bench_Verified")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--instance-ids", nargs="*", default=None)
    p.add_argument("--model-name", required=True, help="goes into predictions as model_name_or_path")
    p.add_argument("--run-id", required=True, help="must be unique per run; the scorer caches on it")
    p.add_argument("--workdir", required=True)
    p.add_argument("--out", required=True, help="predictions jsonl")
    p.add_argument("--index-out", required=True, help="trace index jsonl")
    p.add_argument("--codex-bin", default="codex")
    p.add_argument("--model", default=None, help="codex --model; omit to use ~/.codex/config.toml")
    p.add_argument("--reasoning-effort", default=None,
                   choices=["minimal", "low", "medium", "high", "xhigh"])
    p.add_argument("--sandbox", default="workspace-write",
                   choices=["read-only", "workspace-write", "danger-full-access"],
                   help="read-only cannot edit files, so patches come back empty")
    p.add_argument("--codex-arg", action="append", default=[],
                   help="extra arg passed through to 'codex exec' (repeatable)")
    p.add_argument("--timeout", type=int, default=1800, help="seconds per instance")
    p.add_argument("--env-mode", choices=["host", "docker"], default="host")
    p.add_argument("--keep-repos", action="store_true")
    p.add_argument("--notes", default="")
    args = p.parse_args()

    if args.env_mode == "docker":
        p.error(
            "docker mode not implemented yet. It needs a per-instance image derived "
            "from swebench/sweb.eval.x86_64.<id> with node+codex baked in. Until then "
            "host mode checks out a bare repo, so the project's test deps are NOT "
            "installed and pytest-style tool calls fail fast -- fine for plumbing "
            "checks, not for tool-latency data."
        )

    from datasets import load_dataset

    ds = load_dataset(args.dataset, split=args.split)
    if args.instance_ids:
        wanted = set(args.instance_ids)
        ds = [r for r in ds if r["instance_id"] in wanted]
    else:
        ds = list(ds)[: args.limit] if args.limit else list(ds)

    out, index_out = Path(args.out), Path(args.index_out)
    done = load_done(out)
    todo = [r for r in ds if r["instance_id"] not in done]
    print(f"{len(todo)} instances to run ({len(done)} already in {out})")

    for i, inst in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {inst['instance_id']}", flush=True)
        prediction, index = run_instance(inst, args)
        append(out, prediction)
        append(index_out, index)
        status = index["error"] or f"{index['patch_bytes']}B patch"
        print(f"    {index['elapsed_s']}s  {status}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
