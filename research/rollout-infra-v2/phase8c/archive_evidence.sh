#!/usr/bin/env bash
# Copy Phase 8C outputs into the repository evidence tree (WSL): every receipt (large JSONL gzipped), all adapter
# checkpoints, the final optimizer state of each run (resumable from v024) and the smoke (resume) evidence.
# Usage (WSL): bash archive_evidence.sh REPO_PHASE8C_DIR
set -euo pipefail
dest=$1/evidence
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}/phase8c-runs
archive_run() {  # archive_run SRC_RUN_DIR DEST_DIR FINAL_VERSION
    local src=$1 dst=$2 final=$3
    mkdir -p "$dst/optimizer"
    for f in "$src"/*.json "$src"/updates.jsonl "$src"/graph.jsonl "$src"/resumes.jsonl "$src"/skips.jsonl; do
        [[ -f $f ]] && cp "$f" "$dst/"
    done
    for f in groups iterations draws; do gzip -9 -n -c "$src/$f.jsonl" > "$dst/$f.jsonl.gz"; done
    cp -r "$src/policies" "$dst/policies"
    cp "$src/optimizer/v$(printf %03d "$final").pt" "$dst/optimizer/"
    (cd "$src/optimizer" && sha256sum v*.pt) > "$dst/optimizer/SHA256SUMS"
}
r=$root/phase8c-local-001/runs d=$dest/phase8c-local-001
mkdir -p "$d"
for f in campaign.txt environment.txt phase8c.json; do cp "$r/$f" "$d/"; done
for f in "$r"/*.console.log; do cp "$f" "$d/"; done
gzip -9 -n -c "$r/board.csv" > "$d/board.csv.gz"
archive_run "$r/batched-84143" "$d/batched-84143" 24
archive_run "$r/graph-84143" "$d/graph-84143" 24
s=$root/smoke-e2e27a7/runs d=$dest/smoke-e2e27a7
mkdir -p "$d"
for f in campaign.txt environment.txt; do cp "$s/$f" "$d/"; done
archive_run "$s/graph-91578" "$d/graph-91578" 2
du -sh "$dest"/* "$dest"/phase8c-local-001/*-84143
