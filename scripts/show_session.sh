#!/usr/bin/env bash
# Render what the agent actually did for one instance, as a timeline.
#
#   ./scripts/show_session.sh <index.jsonl> <instance_id> [--output]
#
# --output also prints each command's captured output, truncated.
set -euo pipefail

INDEX="${1:?usage: show_session.sh <index.jsonl> <instance_id> [--output]}"
INSTANCE="${2:?usage: show_session.sh <index.jsonl> <instance_id> [--output]}"
SHOW_OUT=false
[[ "${3:-}" == "--output" ]] && SHOW_OUT=true

REC="$(jq -c --arg i "$INSTANCE" 'select(.instance_id == $i)' "$INDEX" | tail -1)"
[[ -n "$REC" ]] || { echo "no index record for $INSTANCE" >&2; exit 1; }

jq -r '"instance : \(.instance_id)   (\(.repo) @ \(.base_commit[0:8]))
model    : \(.model) / effort \(.reasoning_effort) / sandbox \(.sandbox)
elapsed  : \(.elapsed_s)s     patch: \(.patch_bytes)B     error: \(.error // "none")
log      : \(.log_file)"' <<<"$REC"

mapfile -t SESSIONS < <(jq -r '.session_files[]?' <<<"$REC")
[[ ${#SESSIONS[@]} -gt 0 ]] || { echo "no session files recorded" >&2; exit 1; }

for s in "${SESSIONS[@]}"; do
  echo
  echo "session  : $s"
  echo "---------------------------------------------------------------"
  [[ -f "$s" ]] || { echo "  (missing)"; continue; }
  jq -r --argjson showout "$SHOW_OUT" '
    def clip($n): gsub("\n"; "\\n") | if length > $n then .[0:$n] + " ..." else . end;
    .payload as $p
    | if ($p.item.command // null) then
        (if ($p.started_at_ms and $p.completed_at_ms)
           then ($p.completed_at_ms - $p.started_at_ms) else "?" end) as $ms
        | "\($ms)ms\tEXEC\t" + (($p.item.command | join(" ")) | clip(180))
      elif ($p.content // null) then
        "\t\((($p.role // "agent") | ascii_upcase))\t"
        + ([$p.content[]? | .text? // empty] | join(" ") | clip(400))
      elif ($showout and ($p.output // null)) then
        "\tOUT\t" + ([$p.output[]? | .text? // empty] | join(" ") | clip(400))
      else empty end
  ' "$s"
done
