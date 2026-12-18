<div align="center">

<h1>Augur</h1>

**Prediction-guided serving for agentic LLM workloads.**

Extract cheap semantic signals from each request, fit small models on history,
and let a scheduler act on the prediction — at two decision points that today are
made blind.

</div>

---

## The problem

A coding agent's session decomposes as **Session → Request → Step**. Measured on real
Claude/Codex traces, one step looks like this:

| Per step | Avg | P50 | P90 | P99 | % of wall time |
|---|---|---|---|---|---|
| LLM generation | 11.5s | 4.9s | 20.2s | 1.3m | 40.7% |
| Tool execution | 16.8s | 0.1s | 10.0s | 3.2m | 59.3% |

Two numbers drive everything that follows:

- **Prefix tokens per step: 126K (median), with a 95.7% prefix-cache hit rate.** Context is
  long and almost entirely cached, so anything that evicts the cache costs a full reprefill.
- **Tool execution is 59.3% of wall time.** The GPU sits idle holding a very expensive KV
  cache, waiting on a tool whose duration nobody knows.

So the serving system faces two decisions it currently makes with no information:

1. **Which model should run this step?** Routing every step to the large model wastes
   capacity; routing to the small one costs accuracy, and switching models forces a reprefill.
2. **Keep or evict the KV cache during a tool call?** Keeping it through a 3-minute `pytest`
   wastes HBM. Evicting it before a 100ms `ls` pays a 126K-token reprefill for nothing.

Both are **prediction problems**. Augur is the predictor and the scheduler that consumes it.

## Approach

```
request ──▶ Predictor ──▶ (difficulty, output length, tool latency) ──▶ Scheduler ──▶ action
```

### Predictor

The design constraint comes from a measured capability boundary (see
[JevServe-Bench](https://supercomputing-system-ai-lab.github.io/jevserve-bench/) and our own
pilot in `docs/`):

| JEV is | |
|---|---|
| **Strong** | judging the content in front of it |
| **Weak** | predicting what another system will do |

So we do **not** ask JEV to predict difficulty or latency directly — our pilot shows that
fails (51.7% accuracy vs. 53.8% for always-guessing-Medium; Hard recall only 20.8%).

Instead, JEV extracts **semantic features**, and a small model trained on **historical
traces** does the prediction:

```
bash "curl api.co/v1"
  │
  ├─ JEV ─▶ crosses the network?  yes
  │         reads or writes files? no
  │         local data volume      small
  │         runs a build or test?  no
  │         waits on a human?      no
  │
  └─ ridge regression ─▶ 2,104 ms
```

Rationale: fixed rules are too rigid to capture request-dependent behavior; calling a
frontier LLM per decision is too expensive; JEV is cheaper and faster than an LLM and more
flexible than a rule.

### Scheduler

| Signal | Action |
|---|---|
| Predicted difficulty / can-the-small-model-do-it | Route the step to the appropriate model size |
| Predicted tool latency **short** | Keep KV cache resident in GPU memory — avoid reprefill |
| Predicted tool latency **long** | Evict and offload to CPU; prefetch back before the tool returns |

Model switching is only worth its reprefill cost in specific windows. The ones we target:

- **User-initiated steps**, where the cache hit rate drops to ~84.4% and human thinking time
  gives slack to work in.
- **Queue pressure** on the large model, where queue time already exceeds reprefill time.
- **Context compaction**, where the cache is being rebuilt anyway.

## Repository layout

```
augur/
├── predictor/
│   ├── features/   # JEV prompts and the feature schema
│   ├── models/     # regressors (latency, output length) and classifiers (difficulty)
│   ├── eval/       # evaluation against baselines
│   └── difficulty_predictor.py  # online difficulty percentile from Clef
├── dispatcher/     # session-level model routing server
├── bench/          # SWE-bench harness, Codex + SGLang driver, trace collection
├── trace/          # collected LLM-call / tool-call traces (gitignored)
├── scripts/        # one-off tooling
└── docs/           # methodology notes, pilot results
```

## Status

Pre-MVP. Current focus:

- [ ] **Dataset** — Codex driving an open-weight model (Qwen3.8-27B on SGLang) over
      SWE-bench, logging every LLM call and tool call
- [ ] **Tool-latency predictor** — JEV features + ridge regression
- [ ] **Scheduler MVP** — KV cache keep/evict/prefetch driven by the predictor
- [ ] **Difficulty predictor** — retargeted from subjective 3-tier labels to *can model X
      solve this*, which has ground truth and maps directly onto a routing decision

## Evaluation

Ranked by what the claim rests on:

1. **SLO goodput** — fraction of requests both correct and on time. The claim is not "higher
   is always better" but that the **trade-off moves with load**: switching protects goodput
   under bursts and quality when calm, which no single static plan achieves.
2. **End-to-end accuracy** — the line between this and a pure serving system.
3. **Tail latency (p95) under load** — the standard serving metric, and a denominator of
   goodput.

Secondary: single-request latency, resource cost per correct answer, control-path overhead,
cost-model fidelity (a *ranking* metric, not absolute latency prediction).

Gap we intend to close: **maximum sustainable load at a given goodput target** — goodput as a
function of offered load, not a handful of discrete operating points.

## Related work

| System | Takes |
|---|---|
| [Pythia](https://arxiv.org/abs/2604.25899) | Predictability-driven agent-native serving — closest in motivation |
| [Agentix](https://www.usenix.org/conference/nsdi26/presentation/luo) | Agent programs as the scheduling unit |
| [Continuum](https://arxiv.org/abs/2511.02230) | KV cache time-to-live to survive tool-execution gaps |
| ThunderAgent | Pauses acting-state workflows under memory pressure |
| Dyserve | Offline-profile-guided choice of model and verification policy |

Where we differ: prior program-aware scheduling either assumes a frozen DAG (Dyserve) or
accepts ReAct unpredictability as a hard limit. We argue the gap is **cheap, learned
prediction** — not the workflow shape.
