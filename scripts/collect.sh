#!/usr/bin/env bash
# Run one collection phase and summarise what it produced.
#
#   ./scripts/collect.sh 50
#   ./scripts/collect.sh 150        # resumes: only the 100 new instances run
#
# Phases share one predictions file and one seed, and the sampler is nested
# (the 150-instance draw is a superset of the 50-instance draw at the same
# seed), so the second call picks up where the first stopped.
#
# Each instance has its own ~1.7GB SWE-bench image and they are never reused,
# so images are deleted as we go; 150 instances would otherwise need ~260GB.
# Set KEEP_IMAGES=1 to keep them (scoring then does not have to re-pull).
#
# Env overrides: MODEL EFFORT SEED DATASET SANDBOX TIMEOUT OUT_DIR EVAL KEEP_IMAGES
set -euo pipefail

N="${1:?usage: collect.sh <n-instances>}"
MODEL="${MODEL:-gpt-6-luna}"
EFFORT="${EFFORT:-low}"
SEED="${SEED:-0}"
DATASET="${DATASET:-SWE-bench/SWE-bench_Verified}"
SANDBOX="${SANDBOX:-danger-full-access}"
TIMEOUT="${TIMEOUT:-3600}"
OUT_DIR="${OUT_DIR:-$HOME/preds}"
EVAL="${EVAL:-0}"
KEEP_IMAGES="${KEEP_IMAGES:-0}"
PRUNE=(--prune-images)
if [[ "$KEEP_IMAGES" == "1" ]]; then PRUNE=(); fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${MODEL}-${EFFORT}-s${SEED}"
OUT="${OUT_DIR}/${TAG}.jsonl"
INDEX="${OUT_DIR}/${TAG}.index.jsonl"
RUN_ID="$(date +%Y%m%d%H%M)-${TAG}-n${N}"
WORKDIR="$HOME/swebench-runs/${TAG}"

mkdir -p "$OUT_DIR" "$WORKDIR"

echo "=== phase n=${N}  run_id=${RUN_ID}"
echo "    predictions: ${OUT}"
df -h --output=avail,pcent "$HOME" | tail -1 | sed 's/^/    disk free: /'

cd "$REPO"
uv run python bench/run_swebench.py \
  --env-mode docker \
  --dataset "$DATASET" --split test \
  --sample "$N" --seed "$SEED" \
  --model "$MODEL" --reasoning-effort "$EFFORT" --sandbox "$SANDBOX" \
  --model-name "codex+${MODEL}-${EFFORT}" \
  --run-id "$RUN_ID" \
  --workdir "$WORKDIR" \
  --out "$OUT" --index-out "$INDEX" \
  --timeout "$TIMEOUT" \
  "${PRUNE[@]}"

echo
echo "=== instances by repo"
jq -r .repo "$INDEX" | sort | uniq -c | sort -rn

echo
echo "=== instance outcomes"
jq -r 'if .error then "error" elif .patch_bytes == 0 then "empty-patch" else "patch" end' "$INDEX" \
  | sort | uniq -c

echo
echo "=== tool-call latency over all sessions in this index"
# Codex logs one CommandExecution per tool call, with item.duration (which
# agrees with completed_at_ms - started_at_ms). But when the process exits
# before Codex's first poll, duration records only the spawn handoff -- a few
# microseconds -- not the command. Those rows are left-censored: all we learn
# is "finished within one poll". The observed gap is sharp (0.39ms -> 8.95ms,
# no values between), so 1ms separates the two populations cleanly.
# Mixing them in produces a meaningless p50 of 0, hence the split below.
jq -r '.session_files[]?' "$INDEX" | sort -u | while read -r f; do
  [[ -f "$f" ]] || continue
  jq -r 'select(.payload.item.type=="CommandExecution")
         | (.payload.item.duration.secs*1000 + .payload.item.duration.nanos/1000000)' "$f"
done | sort -n | awk '
  $1 < 1 { censored++; next }
  { a[++n]=$1; s+=$1 }
  END {
    total = n + censored
    if (total == 0) { print "  no tool calls found"; exit }
    printf "  total=%d   censored(<1ms, spawn-only)=%d (%.0f%%)   timed=%d\n",
           total, censored, 100*censored/total, n
    if (n == 0) exit
    printf "  timed (ms): mean=%.0f  p50=%.0f  p90=%.0f  p99=%.0f  max=%.0f\n",
           s/n, a[int(n*0.5)+0], a[int(n*0.9)+0], a[int(n*0.99)+0], a[n]
    over1s=0; over30s=0
    for (i=1;i<=n;i++) { if (a[i]>1000) over1s++; if (a[i]>30000) over30s++ }
    printf "  timed >1s: %d   >30s: %d\n", over1s, over30s
  }'

echo
echo "=== censored share by command (a high share means that command is simply fast)"
jq -r '.session_files[]?' "$INDEX" | sort -u | while read -r f; do
  [[ -f "$f" ]] || continue
  jq -r 'select(.payload.item.type=="CommandExecution")
         | [ (if (.payload.item.duration.secs==0 and .payload.item.duration.nanos < 1000000)
              then "censored" else "timed" end),
             ((.payload.item.command|join(" ")) | sub("^/bin/bash -lc +";"") | split(" ")[0]) ]
         | @tsv' "$f"
done | awk -F'\t' '
  { n[$2]++; if ($1=="censored") c[$2]++ }
  END { for (k in n) printf "  %5d  %-16s censored=%d  timed=%d\n", n[k], k, c[k], n[k]-c[k] }' \
  | sort -rn | head -12

if [[ "$EVAL" == "1" ]]; then
  echo
  echo "=== scoring (run_id ${RUN_ID}-eval)"
  cd "$HOME/SWE-bench"
  uv run python -m swebench.harness.run_evaluation \
    --dataset_name "$DATASET" \
    --predictions_path "$OUT" \
    --max_workers 6 \
    --run_id "${RUN_ID}-eval"
fi

echo
echo "Done. Disk:"
docker system df | sed 's/^/    /'
