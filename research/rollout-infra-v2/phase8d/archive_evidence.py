"""Copy a Phase 8D run directory into the repository: every receipt (graph receipts included), each run's v24
adapter, its final (v24) AdamW state and every policy receipt, the full held-out evaluation, and a SHA-256
manifest of every adapter and AdamW state in the run. Intermediate optimizer states and the other adapters stay
in the run directory and the private evidence dataset. Large JSONL streams and the board log are gzipped.

Usage: python archive_evidence.py RUNS DESTINATION
"""

import gzip
import hashlib
from pathlib import Path
import shutil
import sys

GZIP = ('groups.jsonl', 'draws.jsonl', 'iterations.jsonl', 'board.csv')


def main(runs, dst):
    runs, dst = Path(runs), Path(dst)
    manifest, copied = [], 0
    for path in sorted(runs.rglob('*')):
        if not path.is_file():
            continue
        parts = path.relative_to(runs).parts
        if path.suffix in ('.safetensors', '.pt'):
            manifest.append(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {Path(*parts).as_posix()}')
        if parts[0] == 'evaluate' and 'policies' in parts:
            continue
        if 'optimizer' in parts and path.name != 'v024.pt':
            continue
        if path.name == 'adapter_model.safetensors' and parts[-2] != 'v024':
            continue
        out = dst / Path(*parts)
        out.parent.mkdir(parents=True, exist_ok=True)
        if path.name.endswith(GZIP):
            with path.open('rb') as source, gzip.open(str(out) + '.gz', 'wb', compresslevel=9) as sink:
                shutil.copyfileobj(source, sink)
        else:
            shutil.copy2(path, out)
        copied += 1
    (dst / 'checkpoints.sha256').write_text('\n'.join(manifest) + '\n', encoding='utf-8')
    print('copied', copied, 'manifest', len(manifest))


if __name__ == '__main__':
    main(*sys.argv[1:3])
