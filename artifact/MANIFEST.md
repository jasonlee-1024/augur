# Experiment manifest

Everything needed to identify the runs behind each figure and table of the paper
"Augur: Leveraging Decision Models for Efficient LLM Serving of Coding Agents".
Per-run configurations are in `results/priority/*/*/run_config.json` and
`results/routing_configs/*/*/run_config.json`.

## Models and software

| Item | Version |
| --- | --- |
| LLMs | `Qwen/Qwen3.5-27B`, `Qwen/Qwen3.5-9B` (thinking off, `max_tokens` 4096) |
| Decision model | `Cloudflare/clef`, self-hosted on SGLang, called at `/v1/systemone` |
| Serving engine | SGLang `lmsysorg/sglang:v0.5.23`, HiCache L2 on (`--hicache-size 200`, write-through) |
| Router | sgl-router from our SGLang fork (adds `GET /load/prefill_queue`), github.com/jasonlee-1024/sglang @ `783cfca99e` |
| Agent | mini-swe-agent fork, github.com/jasonlee-1024/mini-swe-agent @ `04d809c`; step limit 200, one shell command per step |
| Augur | this repository; Python >= 3.11, dependencies pinned in `uv.lock` |
| Benchmark | SWE-bench Verified; graded with the SWE-bench harness |
| Platform | Modal (GPUs and one sandbox per task: 0.125-2 CPU, 256-4096 MB) |

## Machines

| Experiment | GPUs |
| --- | --- |
| Pass rates (10 runs x 300 tasks x 2 models) | 1 H200 per model, at its calibrated concurrency (27B: 24, 9B: 40) |
| Single-model load tests | 1 H200 per point |
| Difficulty-aware routing | 3 H200 per run: 27B, 9B, Clef |
| Priority | 1 H200 (27B) per point + 1 shared A100-80GB (Clef) |

## Runs and seeds

| Figure / table | Runs | Seeds and settings |
| --- | --- | --- |
| Fig. 3, 4, 7 (routing) baselines | `load-20261203-v2`: 27B at c12-c40, 9B at c32-c72 (c44 not plotted), 30 min each | 500 tasks shuffled with seed 0, same order at every point |
| Fig. 3, 4, 7 (routing) difficulty-aware | `sys-da-20261204-v2` (round 1), `system_loadtest_round2` (round 2), c48/c64/c72 | the same 300 tasks; `hi` = 1.700, `lo` = 1.068; capacity 27B 24, 9B 40; `Q_ref` 10 s; `w_a` = `w_q` = 1 |
| Fig. 5, Appendix D (priority) | baseline, v1, v2, v3 folders; run IDs in `trace/raw/load_test_system/priority/README.md` | Poisson arrivals, `arrival_seed` 0, 200 tasks; v3: `priority_a` 800 s, `q2_every` 20; 2 runs per policy and rate |
| Fig. 6, Table II (predictability) | pass-rate run `pass-20261205`; Clef progress runs `clef-progress-steps-20261207-150946` (27B), `clef-progress-9b-r1-steps-20261208-144934` (9B) | Spearman over 300 tasks / 831 and 1309 checkpoints |
| Tables IV-V (levels, oracle) | pass-rate run `pass-20261205` | quartiles of 75 tasks, ties broken in seed-0 order |

## Budgets

| Resource | Usage |
| --- | --- |
| GPU | about $2,500 of Modal credit in total (H200 and A100-80GB) |
| API calls | none; all models self-hosted |
| Sandboxes | one per task, up to about 170 at once |
| Wall-clock | 30 min per load-test point; 65-70 min per routed run; about 2 h per priority run |
