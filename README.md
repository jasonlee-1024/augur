# Augur

**Leveraging decision models for efficient LLM serving of coding agents.**

Augur sits between coding agents and an SGLang serving cluster. It asks a decision model
(Clef) typed questions about each task, such as how hard it is, how long it will take and how
far along it is, and uses the answers for two serving decisions:

1. **Model routing**: send each task to a 9B or a 27B model by predicted difficulty and load.
2. **Priority**: give every LLM request its task's predicted remaining time as priority, so the
   engine runs tasks that are about to finish first.

This repository is the artifact of the final paper *Augur: Leveraging Decision Models for
Efficient LLM Serving of Coding Agents* (COMS 6998 AI-Native Computing, and COMS E6998 Scaling
LLMs, Team T11; the SLLM paper is in [`deliverables/`](deliverables/)). Main findings:
remaining-time priority cuts mean task time by 17-53% over FCFS on SWE-bench Verified, while
task-level routing between 9B and 27B brings little goodput gain.

## SLLM final project (Team T11)

**Theme.** Decision models for serving decisions in LLM serving of coding agents: which model
serves a task, and whose request runs first.

**Change since the proposal.** The proposal, *DyComposer: Dynamic Composition of Multi-Agent
Systems*, targeted planning a collaboration pattern, roles and per-role models for each query.
While surveying the field we found that single-agent coding agents had become the dominant
agentic workload. We kept the proposal's core question, which model and how much compute each
piece of work should get, and moved it from multi-agent composition to serving coding agents,
where it appears as model routing and request priority.

**Methods compared (one setup).** Qwen3.5-27B on one NVIDIA H200, SGLang v0.5.23, the same 200
SWE-bench Verified tasks with Poisson arrivals (seed 0) at 134-200 tasks/h, 2 runs per point:

| Policy | Category in the paper's taxonomy | Mean task time vs. FCFS |
| --- | --- | --- |
| FCFS (SGLang default) | baseline, no prediction | — |
| Remaining steps (JS²-like) | predicted remaining steps | −4% to −31% |
| Remaining time + age | size-based + aging | +5% to −29% |
| Remaining time, a = 423 s (v1) | predicted remaining time | −14% to −29% |
| Remaining time, a = 800 s (v3, ours) | predicted remaining time | −17% to −33%; −53% at 200 tasks/h |

Routing compares all 9B, all 27B and difficulty-aware routing on two H200s (closed loop, 48-144
concurrent tasks). Per-run ranges, the quality check and the comparison with published numbers
are in the paper. Total measured task time: about 155 H200-hours (plus one A100-80GB for the
decision model); about $2,500 of Modal GPU credit.

**Rerun.** The smoke test below redraws every figure from the checked-in results; the
"Reproducing the central result" section gives the Modal commands that rerun each policy and
the baseline with fixed seeds.

## Repository layout

```
augur/
├── dispatcher/        # the Augur server: task manager, routing and priority policies
│   ├── server.py      #   FastAPI entry point (python -m dispatcher.server --help)
│   ├── policies.py    #   difficulty-aware routing (bands + load score)
│   ├── priority.py    #   remaining-time priority, progress refresh every 20 steps
│   ├── sessions.py    #   active-task table
│   └── load.py        #   load signals (active tasks, router prefill queue)
├── predictor/         # decision-model questions: difficulty / task length, progress
├── tests/             # unit tests for the dispatcher (pytest)
├── artifact/          # everything needed to reproduce the paper's figures
│   ├── results/       #   machine-readable results (4.5 MB, checked in)
│   ├── extract.py     #   raw traces -> results/
│   ├── figures.py     #   results/ -> every paper figure (smoke test)
│   ├── tables.py      #   results/ -> pass rate by level and oracle-routing tables
│   ├── fig_*.py       #   one script per figure group
│   └── MANIFEST.md    #   seeds, configs, models, machines, versions, budgets
├── deliverables/      # final paper (SLLM, Team T11)
├── website/           # one-page project website (index.html)
└── trace/             # raw traces (about 23 GB, not in git)
```

## Environment

Python >= 3.11 and [uv](https://github.com/astral-sh/uv). All dependencies are pinned in
`uv.lock` (also exported to `requirements.txt` for pip: `pip install -r requirements.txt`):

```bash
uv sync --group artifact      # core + matplotlib for the figures
```

## Smoke test (about 5 s, no GPU, no network)

```bash
uv run --group artifact python artifact/figures.py
uv run pytest -q              # dispatcher unit tests: 28 passed
```

Expected output of the first command ends with `OK: figures in .../artifact/figures` and
prints the numbers behind Fig. 5, e.g.

```
Mean task time
  134/h  FCFS    782 s  v3    599 s  −23%
  ...
  200/h  FCFS   2716 s  v3   1267 s  −53%
```

## Reproducing the central result (Fig. 5: remaining-time priority vs. FCFS)

There are three levels, from cheapest to full rerun.

**1. From the checked-in results (seconds).** `artifact/results/priority/` holds every
priority run (`sessions.jsonl`: arrival, end and exit status of each task; `run_config.json`).
`python artifact/fig_priority.py` recomputes mean and p90 task time per policy and rate and
draws Fig. 5. Expected: v3 lowers mean task time at every rate, by 17-33% at 134-180 tasks/h
and by about 53% at 200 tasks/h; run-to-run variation near 160 tasks/h is up to about 35%.

**2. From the raw traces.** With the raw traces in `trace/raw/`, `python
artifact/extract.py` rebuilds `artifact/results/` (it also computes the routing numbers; see
its docstring for every formula).

**3. Rerunning the experiments on Modal (about 2 h per point, 1 H200 + 1 A100).** The
launch scripts live in a sibling `modal/` directory and mount the agent and SGLang forks, so
check out the workspace as:

```
workspace/
├── augur/            # this repository
├── modal/            # Modal launch scripts (swe_system.py, swe_trace.py, swe_passrate.py, ...)
├── mini-swe-agent/   # github.com/jasonlee-1024/mini-swe-agent @ 04d809c
└── sglang/           # github.com/jasonlee-1024/sglang @ 783cfca99e (sgl-router changes)
```

```bash
cd modal
# Priority (Fig. 5): FCFS and remaining-time priority (v3), two rounds
uv run modal run --detach swe_system.py::priority_sweep \
    --modes fcfs,remaining --rates 134,147,160,180,200 --a 800 --version v3
# Routing, difficulty-aware (Fig. 3, 4)
uv run modal run --detach swe_system.py::sweep --policies difficulty_aware --levels 48,64,72 --evaluate
# Routing baselines: single-model load tests (Fig. 3, 4)
uv run modal run --detach swe_trace.py::loadtest
# Pass rates, 2 models x 10 runs (success rates, level and oracle tables, Fig. 6)
uv run modal run --detach swe_passrate.py::main
```

Each command writes its traces to the `augur-traces` Modal volume; `::download` entry points in
the same scripts fetch them into `augur/trace/raw/`.

## Figure and table map

| Paper | Script | Input |
| --- | --- | --- |
| Fig. 3 throughput / goodput | `artifact/fig_routing.py` -> `fig_sweep_thr_good.png` | `results/routing.json` |
| Fig. 4 best goodput | `artifact/fig_routing.py` -> `fig_sweep_best.png` | `results/routing.json` |
| Fig. 5 priority mean / p90 | `artifact/fig_priority.py` -> `fig_priority_mean_p90.png` | `results/priority/` |
| Fig. 6 predictability | `artifact/fig_predictability.py` | Spearman values listed in the script, with their source runs |
| Fig. 7 routing mean task time | `artifact/fig_routing.py` -> `fig_sweep_mean.png` | `results/routing.json` |
| Pass rate by level; oracle-routing goodput (tables) | `artifact/tables.py` | `results/passrate.jsonl`, `results/passrate_times.json` |
| Appendix B other priority strategies | `artifact/fig_priority.py` logic over `results/priority/{v1,v2}` | `results/priority/` |
| Appendix E budget | `artifact/MANIFEST.md` | — |

## Running Augur

```bash
uv run python -m dispatcher.server --help
```

The dispatcher exposes an OpenAI-compatible endpoint; agents tag each request with a task
(session) ID and call `POST /session/finish` when a task ends. `system_design.md` describes the
design in detail.

## Data, models and licenses

| Item | License |
| --- | --- |
| This code | MIT (`LICENSE`) |
| SWE-bench Verified | see the SWE-bench repository and dataset card |
| Qwen3.5-27B, Qwen3.5-9B | see the Hugging Face model cards |
| Clef (`Cloudflare/clef`) | Apache 2.0 (per Cloudflare's release post) |

## AI tool use

We used Cursor and Claude Code to assist with approach design, system design, code
implementation and drafting. Every design decision, configuration and reported number was
checked by the author against the raw traces and the scripts that produce each figure and table.

## Acknowledgments

Advised by a professor and a PhD student. Experiments were sponsored by Modal with $5,000 in
GPU credits.
