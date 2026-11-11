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
import hashlib
import platform
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

CODEX_SESSIONS = Path.home() / ".codex" / "sessions"

PROMPT = """\
You are fixing a bug in this repository. The project and its test
dependencies are already installed in the environment you are running in.

1. Reproduce the problem described below.
2. Fix it by editing the source.
3. Run the repository's existing tests that cover the code you changed, and
   iterate until they pass.

Do not modify any test file. Do not commit.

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


def docker(*args: str, timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)


def is_elf(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) == b"\x7fELF"
    except OSError:
        return False


def resolve_codex_binary(codex_bin: str) -> Path:
    """Find a binary that runs without node, for bind-mounting into a container.

    `which codex` is usually a `#!/usr/bin/env node` shim, and the SWE-bench
    images have no node. The npm package ships prebuilt native binaries, so
    fall back to searching it for an ELF executable.
    """
    found = shutil.which(codex_bin)
    if not found:
        raise RuntimeError(f"{codex_bin} not on PATH")
    entry = Path(found).resolve()
    if is_elf(entry):
        return entry

    pkg = next((d for d in entry.parents if (d / "package.json").is_file()), None)
    if pkg is None:
        raise RuntimeError(f"{entry} is not a native binary and no npm package root was found")

    machine = platform.machine()  # x86_64 / aarch64
    candidates = [f for f in pkg.rglob("*") if f.is_file() and is_elf(f)]
    candidates = [f for f in candidates if machine in f.name or machine in str(f.parent)] or candidates
    # musl builds are statically linked, so they survive any base image's glibc
    candidates.sort(key=lambda f: (0 if "musl" in str(f) else 1, len(str(f))))
    if not candidates:
        raise RuntimeError(
            f"no native codex binary under {pkg}; pass --container-codex with an explicit path"
        )
    return candidates[0]


def run_in_docker(inst: dict, args: argparse.Namespace, cmd_tail: list[str],
                  log_path: Path) -> tuple[str, str | None, str]:
    """Run codex inside the instance's own SWE-bench image; return (patch, error, head)."""
    image = inst.get("image")
    if not image:
        return "", "dataset row has no 'image' column; use SWE-bench/SWE-bench_Verified", ""

    name = "augur-" + inst["instance_id"].replace("__", "-")
    codex_host = Path(args.container_codex) if args.container_codex \
        else resolve_codex_binary(args.codex_bin)
    docker("rm", "-f", name)

    pull = docker("pull", image, timeout=args.pull_timeout)
    if pull.returncode != 0:
        return "", f"docker pull failed: {pull.stderr.strip()[-300:]}", ""

    up = docker(
        "run", "-d", "--name", name, "--network", "host",
        "-v", f"{codex_host.parent}:/opt/codex-bin:ro",
        "-v", f"{Path.home() / '.codex'}:/root/.codex",
        image, "sleep", "infinity",
    )
    if up.returncode != 0:
        return "", f"docker run failed: {up.stderr.strip()[-300:]}", ""

    try:
        docker("exec", name, "git", "config", "--global", "--add", "safe.directory", "/testbed")
        head = docker("exec", "-w", "/testbed", name, "git", "rev-parse", "HEAD").stdout.strip()

        # Put the testbed conda env first rather than wrapping in `bash -lc`, so the
        # prompt stays a real argv element and needs no shell quoting. Child processes
        # codex spawns for its tool calls inherit this PATH.
        # /opt/codex-bin first so codex finds its sibling helpers (code-mode host etc.);
        # the testbed env next so the agent's own commands get the right python.
        env_path = ("/opt/codex-bin:/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin"
                    ":/usr/local/bin:/usr/bin:/bin")
        proc = docker(
            "exec", "-w", "/testbed",
            "-e", f"PATH={env_path}",
            "-e", "CONDA_DEFAULT_ENV=testbed",
            "-e", "CODEX_HOME=/root/.codex",
            name, *cmd_tail,
            timeout=args.timeout,
        )
        log_path.write_text(f"$ {' '.join(cmd_tail)}\n\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}")
        error = None
        if proc.returncode != 0:
            error = f"codex exit {proc.returncode}: {proc.stderr.strip()[-500:]}"

        docker("exec", "-w", "/testbed", name, "git", "add", "-A")
        patch = docker("exec", "-w", "/testbed", name, "git", "diff", "--cached").stdout
        return patch, error, head
    except subprocess.TimeoutExpired:
        patch = docker("exec", "-w", "/testbed", name, "git", "diff", "--cached").stdout
        return patch, f"timeout after {args.timeout}s", ""
    finally:
        if not args.keep_containers:
            docker("rm", "-f", name)
        if args.prune_images:
            # Each instance has its own ~1.7GB image and is visited once, so
            # dropping it costs no re-pull. 150 instances otherwise need ~260GB.
            docker("rmi", "-f", image)


def stratify_by_repo(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Spread the sample across repositories.

    The dataset is ordered by instance_id, so the first N rows are one or two
    projects. Tool-call latency is dominated by how long a project's test
    suite takes, so a single-repo sample has a latency distribution that says
    nothing about the workload as a whole.
    """
    rng = random.Random(seed)
    by_repo: dict[str, list[dict]] = {}
    for row in rows:
        by_repo.setdefault(row["repo"], []).append(row)
    for group in by_repo.values():
        rng.shuffle(group)

    picked: list[dict] = []
    repos = sorted(by_repo)
    while len(picked) < n and any(by_repo[r] for r in repos):
        for repo in repos:
            if by_repo[repo] and len(picked) < n:
                picked.append(by_repo[repo].pop())
    rng.shuffle(picked)
    return picked


def run_instance(inst: dict, args: argparse.Namespace) -> tuple[dict, dict]:
    instance_id = inst["instance_id"]
    repo_dir = Path(args.workdir) / instance_id

    cmd = [args.codex_bin, "exec", "--sandbox", args.sandbox]
    if args.model:
        cmd += ["--model", args.model]
    if args.reasoning_effort:
        cmd += ["-c", f'model_reasoning_effort="{args.reasoning_effort}"']
    prompt = args.prompt_template.format(**inst)
    cmd += args.codex_arg + [prompt]

    before = sessions()
    started_at, t0 = now(), time.monotonic()
    error = None
    patch = ""
    head = inst["base_commit"]

    log_path = Path(args.workdir) / f"{instance_id}.codex.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if args.env_mode == "docker":
        try:
            patch, error, head = run_in_docker(inst, args, cmd, log_path)
        except Exception as exc:  # noqa: BLE001 - one bad instance must not kill the run
            error = f"{type(exc).__name__}: {exc}"
    else:
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        try:
            checkout(inst["repo"], inst["base_commit"], repo_dir)
            proc = subprocess.run(
                cmd, cwd=repo_dir, capture_output=True, text=True, timeout=args.timeout
            )
            log_path.write_text(f"$ {' '.join(cmd)}\n\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}")
            if proc.returncode != 0:
                error = f"codex exit {proc.returncode}: {proc.stderr.strip()[-500:]}"
            patch = collect_patch(repo_dir)
        except subprocess.TimeoutExpired:
            error = f"timeout after {args.timeout}s"
            patch = collect_patch(repo_dir) if repo_dir.exists() else ""
        except Exception as exc:  # noqa: BLE001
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
        "head_commit": head,
        "image": inst.get("image"),
        "session_files": new_sessions,
        "started_at": started_at,
        "ended_at": ended_at,
        "elapsed_s": round(elapsed, 3),
        "patch_bytes": len(patch),
        "log_file": str(log_path),
        "error": error,
        "run_id": args.run_id,
        "model_name": args.model_name,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "sandbox": args.sandbox,
        "codex_cmd": cmd[:-1],
        "prompt_sha256": hashlib.sha256(args.prompt_template.encode()).hexdigest()[:12],
        "env_mode": args.env_mode,
        "concurrency": 1,
        "notes": args.notes,
        "seed": args.seed,
    }

    if args.env_mode == "host" and not args.keep_repos:
        shutil.rmtree(repo_dir, ignore_errors=True)
    return prediction, index


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="SWE-bench/SWE-bench_Verified",
                   help="docker mode needs the 'image' column, which princeton-nlp/* lacks")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None,
                   help="first N rows; the dataset is repo-ordered, so prefer --sample")
    p.add_argument("--sample", type=int, default=None,
                   help="N instances spread evenly across repos")
    p.add_argument("--seed", type=int, default=0)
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
    p.add_argument("--container-codex", default=None,
                   help="host path to a native codex binary to mount into the container; "
                        "auto-detected from the npm package when omitted")
    p.add_argument("--keep-containers", action="store_true")
    p.add_argument("--prune-images", action="store_true",
                   help="delete each instance image after its run (docker mode)")
    p.add_argument("--pull-timeout", type=int, default=1800)
    p.add_argument("--prompt-file", default=None,
                   help="override the built-in prompt; {problem_statement} is substituted")
    p.add_argument("--notes", default="")
    args = p.parse_args()
    args.prompt_template = (
        Path(args.prompt_file).read_text() if args.prompt_file else PROMPT
    )

    from datasets import load_dataset

    ds = load_dataset(args.dataset, split=args.split)
    if args.instance_ids:
        wanted = set(args.instance_ids)
        ds = [r for r in ds if r["instance_id"] in wanted]
    elif args.sample:
        ds = stratify_by_repo(list(ds), args.sample, args.seed)
    else:
        ds = list(ds)[: args.limit] if args.limit else list(ds)

    out, index_out = Path(args.out), Path(args.index_out)
    done = load_done(out)
    todo = [r for r in ds if r["instance_id"] not in done]
    if args.env_mode == "docker":
        binary = Path(args.container_codex) if args.container_codex else resolve_codex_binary(args.codex_bin)
        print(f"mounting codex bin dir: {binary.parent}")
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
