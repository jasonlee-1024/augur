# Augur

**Leveraging decision models for efficient LLM serving of coding agents.**

Augur sits between coding agents and an SGLang serving cluster. It asks a decision model
(Clef) typed questions about each task, such as how hard it is, how long it will take and how
far along it is, and uses the answers for two serving decisions:

1. **Model routing**: send each task to a 9B or a 27B model by predicted difficulty and load.
2. **Priority**: give every LLM request its task's predicted remaining time as priority, so the
   engine runs tasks that are about to finish first.

This repository is the artifact of the COMS 6998 final paper *Augur: Leveraging Decision
Models for Efficient LLM Serving of Coding Agents*. Main findings: remaining-time priority cuts
mean task time by 17-53% over FCFS on SWE-bench Verified, while task-level routing between 9B
and 27B brings little goodput gain.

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
│   ├── tables.py      #   results/ -> Tables IV and V
│   ├── fig_*.py       #   one script per figure group
│   └── MANIFEST.md    #   seeds, configs, models, machines, versions, budgets
├── website/           # one-page project website (index.html)
└── trace/             # raw traces (about 23 GB, not in git)
```

## Environment

Python >= 3.11 and [uv](https://github.com/astral-sh/uv). All dependencies are pinned in
`uv.lock`:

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
# Pass rates, 2 models x 10 runs (success rates, Tables IV-V, Fig. 6)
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
| Table IV pass rate by level, Table V oracle goodput | `artifact/tables.py` | `results/passrate.jsonl`, `results/passrate_times.json` |
| Appendix B other priority strategies | `artifact/fig_priority.py` logic over `results/priority/{v1,v2}` | `results/priority/` |
| Appendix E budget | `artifact/MANIFEST.md` | — |

## Running Augur

```bash
uv run python -m dispatcher.server --help
```

The dispatcher exposes an OpenAI-compatible endpoint; agents tag each request with a task
(session) ID and call `POST /session/finish` when a task ends. `system_design.md` describes the
design in detail.

## Acknowledgments

Advised by Prof. Zishen Wan and Jiayi Qian (PhD student, Georgia Tech). Experiments were
sponsored by Modal with $5,000 in GPU credits.
