#!/usr/bin/env bash
# This branch's stand-in task (Lamplight 0293 cloud check): runs lamplight/bench/kv-tiers-qsa/start.sh from the same
# commit instead of the 27B bench. Remove this file before the branch merges, so lamplight-next keeps the 27B bench.
set -uo pipefail
curl -fsSL --retry 4 "https://raw.githubusercontent.com/${REPO:-MouseWurX/Lamplight}/$LAMPLIGHT_REF/lamplight/bench/kv-tiers-qsa/start.sh" -o "$KIT/kv-tiers-qsa.sh" ||
  { echo "CHECK - could not fetch the kv-tiers-qsa kit" > "$OUT/summary.txt"; exit 1; }
STANDIN=1 OUT="$OUT" bash "$KIT/kv-tiers-qsa.sh"
