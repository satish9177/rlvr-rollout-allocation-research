#!/usr/bin/env bash
# Copy Phase 8B run outputs into the repository evidence tree (WSL). The development smoke is kept apart.
# Usage (WSL): bash archive_evidence.sh REPO_PHASE8B_DIR
set -euo pipefail
dest=$1/evidence
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}/phase8b-runs
copy() {  # copy SRC DST [gz]
    mkdir -p "$(dirname "$2")"
    if [[ ${3:-} == gz ]]; then gzip -9 -n -c "$1" > "$2.gz"; else cp "$1" "$2"; fi
}
s=$root/smoke-660c53a/runs d=$dest/development-smoke/smoke-660c53a
for f in environment.txt campaign.txt tests.console.log; do copy "$s/$f" "$d/$f"; done
copy "$s/qualify/qualify.json" "$d/qualify.json"
r=$root/phase8b-local-001/runs d=$dest/phase8b-local-001
for f in environment.txt campaign.txt tests.console.log qualify.console.log; do copy "$r/$f" "$d/$f"; done
copy "$r/qualify/qualify.json" "$d/qualify.json"
copy "$r/qualify/equivalence.jsonl" "$d/equivalence.jsonl" gz
copy "$r/qualify/identity.json" "$d/identity.json"
copy "$r/board.csv" "$d/board.csv" gz
tr '\r' '\n' < "$r/nsys.console.log" | grep -v '^\[\|^$\|%' > "$d/nsys.console.log" || true
copy "$r/nsys/phase8b.nsys-rep" "$d/nsys/phase8b.nsys-rep"
for f in "$r"/nsys/*.csv; do copy "$f" "$d/nsys/$(basename "$f")"; done
copy "$r/nsys-qualify/qualify.json" "$d/nsys/nsys-section.json"
du -sh "$dest"/*
