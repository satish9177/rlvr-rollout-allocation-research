#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# != 2 || ! $1 =~ ^(hf|vllm|sglang)$ ]]; then
    echo "Usage: $0 hf|vllm|sglang NEW_VENV" >&2
    exit 2
fi
engine=$1
venv=$2
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo 'The pinned GPU package environments require Linux x86_64.' >&2
    exit 2
fi
if [[ -e $venv ]]; then
    echo "Use a new virtual environment path: $venv" >&2
    exit 2
fi
python3.11 -m venv "$venv"
"$venv/bin/python" -m pip install --upgrade 'pip==25.2'
"$venv/bin/python" -m pip install --prefer-binary -r "$here/requirements/$engine.txt"
"$venv/bin/python" -m pip check
"$venv/bin/python" -m pip freeze > "$venv/phase2a.freeze.txt"
