# System Design

Client–server architecture.

- **Client**: mini-swe-agent
- **Server**: Scheduler + Router

## Client — mini-swe-agent

When calling the LLM, add the following extra field to the request body:

- `SessionId`

When the session completes, call `POST /session/finish` with its `SessionId`.

## Server — Scheduler

### Dispatcher

**Function** `dispatch`

**Parameters**

| Name | Description |
|---|---|
| `Prompt` | Request prompt |
| `SessionId` | Session identifier |

The step number is no longer a parameter; the server tracks it in the active session list.

**Flow**

1. If `SessionId` is not in the active session list, create a session with `start_time` = now.
2. Set the session's `status` to `llm` and `last_active_time` to now.
3. Increment the session's `current_step` by 1.
4. If `current_step` = 1, choose a model with the configured policy (see Policies below) and store it in the session's `model`.
5. Dispatch the request to the session's `model`.
6. Stream the LLM output back to the client.
7. When the LLM call finishes or fails, set the session's `status` to `tool-call`.

**Policies**: decided once per session, at its first request (`current_step` = 1). The policy is selected at startup.

| Policy | Rule |
|---|---|
| `random` (default) | Big or small model with equal probability |
| `difficulty_aware` | Difficulty bands plus load, below |

**`difficulty_aware`**: predict difficulty with Clef (see [Predictor](#predictor)), then apply three bands by Clef's raw score `d` (expected level, 0–3):

| Band | Rule |
|---|---|
| `d ≥ hi` | big model |
| `d ≤ lo` | small model |
| `lo < d < hi` | load only (difficulty not used): `score > 0` → big model, otherwise small model |

```
A_m = active_sessions_m / capacity_m                  # agent load; active_sessions_m = sessions in the active session list assigned to m
Q_m = EWMA(estimated_prefill_queue_ms_m) / Q_ref      # real-time load

score = w_a · clip(A_small − A_big, −1, 1)
      + w_q · clip(Q_small − Q_big, −1, 1)
```

**Parameters** (configurable at startup; used by `difficulty_aware`)

| Name         | Meaning                                                 | Initial value                    |
| ------------ | ------------------------------------------------------- | -------------------------------- |
| `hi`         | Above it, always big model (raw score)                  | 1.700 (Clef 27B 80th percentile) |
| `lo`         | Below it, always small model (raw score)                | 1.068 (Clef 27B 20th percentile) |
| `w_a`        | Weight of agent load; 0 turns it off                    | 1                                |
| `w_q`        | Weight of real-time load; 0 turns it off                | 1                                |
| `Q_ref`      | Normalizer for prefill queue time (ms), shared by both models | 10000 ms (10 s)            |
| `capacity_m` | Capacity of each model (max concurrent sessions)        | 27B: 24, 9B: 40                  |

`Q_ref` and `capacity_m` are calibrated from the load test (`load_test.md`): one H200 per model, L2 on (`--hicache-size 200`). `capacity_m` is the lowest concurrency at which step throughput reaches its plateau with `queue_ms` p90 at or below `Q_ref`. Recalibrate when the GPU, model, L2 setting or agent changes.

### Active session list

Sessions currently active, kept in memory on the server.

| Field | Description |
|---|---|
| `session_id` | Session identifier |
| `status` | `llm`: an LLM call is in progress; `tool-call`: the LLM call has finished or failed, and the client is running tools |
| `current_step` | Number of LLM calls made by the session so far |
| `model` | Model assigned at the first request; later steps go to the same model |
| `start_time` | Time the session was created (its first request) |
| `last_active_time` | Time of the session's latest request |

### Session finish

**Endpoint** `POST /session/finish`

**Parameters**

| Name | Description |
|---|---|
| `SessionId` | Session identifier |

The client calls it when a session completes. The server removes that session from the active session list, and also removes every session whose `last_active_time` is more than 10 minutes ago (no new request for 10 minutes).

### Predictor

Predict difficulty with Clef (`Cloudflare/clef`), self-hosted on SGLang and called at `POST /v1/systemone`, using the question in [difficulty_prediction_final.md](difficulty_prediction_final.md). The state is `{issue}`. The returned `score` (expected level, 0–3) is compared directly with `hi` and `lo`. Their defaults are the 80th and 20th percentiles of Clef 27B's scores on the 500 SWE-bench Verified tasks (state `{repo, issue}`), and must be recomputed when the model, state, or question changes.

### Config

Set at startup.

| Item | Value |
|---|---|
| Big model endpoint | required, no default |
| Small model endpoint | required, no default |
| Dispatch policy | `random` (default) or `difficulty_aware` |
| Predictor (Clef) endpoint | required by `difficulty_aware`, no default |

## Server — Router

Add a new interface that returns `estimated_prefill_queue_ms`: the estimated prefill queueing delay, averaged over all nodes.

- Endpoint: `GET /load/prefill_queue`, implemented in `sglang/sgl-router/src/server/routes/load.rs`.
- Engines must run with both `--kv-events-config` and `--load-publish-endpoint auto`; the router reads load from that feed.

Response:

```
{
  "estimated_prefill_queue_ms": 333.3,      // mean over workers
  "num_workers": 2,
  "workers": [
    {"url": "http://a:30000", "estimated_prefill_queue_ms": 666.7, "reported": true},
    {"url": "http://b:30000", "estimated_prefill_queue_ms": 0.0,   "reported": false}
  ]
}
```

### Inputs (per rank *r*)

| Metric | Meaning |
|---|---|
| `total_prefill_uncached_tokens` | Cumulative uncached tokens prefilled |
| `total_prefill_busy_us` | Cumulative time spent in prefill (µs) |
| `num_waiting_uncached_tokens` | Uncached tokens currently waiting for prefill |

Δ is the change of a cumulative counter between two consecutive samples.

### Computation

**Step 1 — prefill rate of each rank (tokens/s):**

```
rate_r = Δtotal_prefill_uncached_tokens_r / Δtotal_prefill_busy_us_r × 1e6
```

**Step 2 — per node n: throughput and queue delay:**

```
throughput_n = Σ_{r ∈ n} rate_r                                         # tokens/s
queue_ms_n   = 1000 × Σ_{r ∈ n} num_waiting_uncached_tokens_r / throughput_n
```

**Step 3 — average over all N nodes:**

```
estimated_prefill_queue_ms = (1 / N) × Σ_n queue_ms_n
```
