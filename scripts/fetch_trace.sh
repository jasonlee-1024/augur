#!/usr/bin/env bash
# Pull a collection run's trace off the GCP VM into trace/raw/<tag>/.
#
#   ./scripts/fetch_trace.sh                 # default tag
#   TAG=gpt-6-luna-medium-s0 ./scripts/fetch_trace.sh
#
# The index on the VM stores absolute VM paths for the session and log files,
# which do not resolve once copied off. The bundle therefore ships index.jsonl
# with those rewritten relative to the bundle root, and index.vm.jsonl with the
# originals kept for provenance.
#
# Env overrides: TAG ZONE INSTANCE PROJECT DEST
set -euo pipefail

TAG="${TAG:-gpt-6-luna-low-s0}"
ZONE="${ZONE:-us-central1-c}"
INSTANCE="${INSTANCE:-instance-20261110-183832}"
PROJECT="${PROJECT:-high-performance-ml-489815}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${DEST:-$REPO/trace/raw}"

ssh_vm() { gcloud compute ssh --zone "$ZONE" "$INSTANCE" --tunnel-through-iap \
             --project "$PROJECT" --command "$1" 2>&1 \
             | grep -v '^WARNING:\|NumPy\|^$\|cloud.google.com/iap' || true; }

# This drives the VM from outside. Run on the VM, gcloud has no ssh scope and
# every step fails in a way that only shows up at the final tar.
if [[ "$(hostname)" == "$INSTANCE" ]]; then
  echo "run this from your laptop, not from ${INSTANCE} -- it ssh's into the VM itself" >&2
  exit 1
fi
if ! gcloud compute instances describe "$INSTANCE" --zone "$ZONE" --project "$PROJECT" \
       --format='value(name)' >/dev/null 2>&1; then
  echo "cannot reach ${INSTANCE}: check gcloud auth and that the instance is running" >&2
  exit 1
fi

if ssh_vm 'pgrep -f "[r]un_swebench.py" >/dev/null && echo BUSY' | grep -q BUSY; then
  echo "WARNING: a collection is still running on the VM; this will be a partial snapshot." >&2
fi

echo "=== packaging ${TAG} on ${INSTANCE}"
ssh_vm "TAG=${TAG} bash -s" <<'REMOTE'
set -euo pipefail
INDEX=~/preds/${TAG}.index.jsonl
[[ -f "$INDEX" ]] || { echo "no index at $INDEX" >&2; exit 1; }
STAGE=/tmp/augur-trace/${TAG}
rm -rf /tmp/augur-trace && mkdir -p "$STAGE"/sessions "$STAGE"/logs

cp ~/preds/${TAG}.jsonl "$STAGE"/predictions.jsonl
cp "$INDEX"             "$STAGE"/index.vm.jsonl
jq -r '.session_files[]?'   "$INDEX" | sort -u | while read -r f; do [[ -f "$f" ]] && cp "$f" "$STAGE"/sessions/; done
jq -r '.log_file? // empty' "$INDEX" | sort -u | while read -r f; do [[ -f "$f" ]] && cp "$f" "$STAGE"/logs/; done

jq -c '.session_files = [(.session_files // [])[] | "sessions/" + (split("/")|last)]
       | if .log_file then .log_file = "logs/" + (.log_file|split("/")|last) else . end' \
   "$INDEX" > "$STAGE"/index.jsonl

{ echo "augur trace bundle"
  echo "source   : $(hostname)"
  echo "exported : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "tag      : ${TAG}"
  echo "instances: $(wc -l < "$INDEX")"
  echo "running  : $(pgrep -f run_swebench.py >/dev/null && echo 'yes - PARTIAL SNAPSHOT' || echo no)"
  echo "layout   : index.jsonl (bundle-relative paths), index.vm.jsonl (originals),"
  echo "           predictions.jsonl, sessions/, logs/"
  echo "caveat   : ~62% of CommandExecution rows are left-censored -- item.duration"
  echo "           records only the spawn handoff when the process exits before"
  echo "           Codex's first poll. Read duration < 1ms as '< ~10ms, exact value"
  echo "           unknown', never as 0."
} > "$STAGE"/MANIFEST.txt

cd /tmp/augur-trace && tar czf /tmp/augur-trace.tar.gz "${TAG}"
echo "  staged $(ls "$STAGE"/sessions | wc -l) sessions, $(ls "$STAGE"/logs | wc -l) logs"
REMOTE

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
echo "=== downloading"
gcloud compute scp --zone "$ZONE" --tunnel-through-iap --project "$PROJECT" \
  "${INSTANCE}:/tmp/augur-trace.tar.gz" "$TMP/bundle.tar.gz" 2>&1 | grep -v 'NumPy\|cloud.google.com/iap\|^WARNING:\|^$' || true

[[ -s "$TMP/bundle.tar.gz" ]] || { echo "download produced no bundle; see the error above" >&2; exit 1; }

mkdir -p "$DEST"
rm -rf "${DEST:?}/${TAG}"
tar xzf "$TMP/bundle.tar.gz" -C "$DEST"

cd "$DEST/$TAG"
missing=0
while read -r f; do [[ -f "$f" ]] || { echo "  MISSING $f"; missing=1; }; done \
  < <(jq -r '.session_files[]?' index.jsonl | sort -u)
[[ $missing -eq 0 ]] || { echo "bundle is incomplete" >&2; exit 1; }

echo "=== ${DEST}/${TAG}"
echo "    instances : $(wc -l < index.jsonl)"
echo "    sessions  : $(ls sessions | wc -l)   logs: $(ls logs | wc -l)   $(du -sh . | cut -f1)"
