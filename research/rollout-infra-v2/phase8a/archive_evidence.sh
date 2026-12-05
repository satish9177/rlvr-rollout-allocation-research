#!/usr/bin/env bash
# Copy Phase 8A run outputs into the repository evidence tree (WSL). Battery-powered and AC-powered runs go to
# separate directories and are never summarized together.
# Usage (WSL): bash archive_evidence.sh REPO_PHASE8A_DIR
set -euo pipefail
dest=$1/evidence
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}/phase8a-runs
copy() {  # copy SRC DST [gzip]
    mkdir -p "$(dirname "$2")"
    if [[ ${3:-} == gz ]]; then gzip -9 -n -c "$1" > "$2.gz"; else cp "$1" "$2"; fi
}
# Battery-powered diagnostic smoke (GPU power-capped at 35 W): diagnostic only.
b=$root/smoke-42c01ab/runs d=$dest/battery-diagnostic/smoke-42c01ab
for f in environment.txt campaign.txt; do copy "$b/$f" "$d/$f"; done
copy "$b/profile/profile.json" "$d/profile.json" gz
copy "$b/board.csv" "$d/board.csv" gz
# AC-power sanity check against Phase 7A.
s=$root/sanity-ac-1 d=$dest/ac-sanity
copy "$s/out/sanity.json" "$d/sanity.json"
copy "$s/board.csv" "$d/board.csv" gz
# AC smoke of the v2 sections (sync, graph) before the bounded run.
s=$root/smoke-9643862/runs d=$dest/ac-smoke/smoke-9643862
for f in environment.txt campaign.txt; do copy "$s/$f" "$d/$f"; done
copy "$s/profile/profile.json" "$d/profile.json"
# The bounded AC run.
r=$root/phase8a-local-001/runs d=$dest/phase8a-local-001
for f in environment.txt campaign.txt; do copy "$r/$f" "$d/$f"; done
copy "$r/profile/profile.json" "$d/profile.json" gz
grep -v 'CUPTI' "$r/profile.console.log" > "$d/profile.console.log" || true
tr '\r' '\n' < "$r/nsys.console.log" | grep -v '^\[\|^$\|%' > "$d/nsys.console.log" || true
copy "$r/board.csv" "$d/board.csv" gz
for f in "$r"/profile/traces/*.gz; do copy "$f" "$d/traces/$(basename "$f")"; done
copy "$r/nsys/phase8a.nsys-rep" "$d/nsys/phase8a.nsys-rep"
for f in "$r"/nsys/*.csv; do copy "$f" "$d/nsys/$(basename "$f")"; done
copy "$r/nsys-profile/profile.json" "$d/nsys/nsys-section.json"
du -sh "$dest"/*
