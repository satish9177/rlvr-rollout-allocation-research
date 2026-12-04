"""Copy a Phase 6B run into the repository: every receipt, plus the E_tok and v24 adapters and the v24
AdamW state of each run (the full checkpoint chain stays in the run directory and the private dataset)."""

import json
from pathlib import Path
import shutil
import sys


def main(runs, dst):
    runs, dst = Path(runs), Path(dst)
    targets = {r['name']: r for r in json.loads((runs / 'targets.json').read_text())['runs']}
    copied = 0
    for path in sorted(runs.rglob('*')):
        if not path.is_file():
            continue
        parts = path.relative_to(runs).parts
        if 'policies' in parts or 'optimizer' in parts:
            if parts[0] == 'evaluate':
                continue
            name = f"{parts[0]}-{parts[1].split('-')[1]}"
            version = int(parts[3][1:4])
            if 'optimizer' in parts and version != 24:
                continue
            if 'policies' in parts and version not in {targets[name]['e_tok'], 24}:
                continue
        out = dst / Path(*parts)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)
        copied += 1
    print('copied', copied)


if __name__ == '__main__':
    main(*sys.argv[1:3])
