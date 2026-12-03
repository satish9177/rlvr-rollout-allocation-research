#!/usr/bin/env bash
# Build a pinned engine venv on the GPU host's local disk with uv (managed CPython 3.11).
# Same pinned requirements/*.txt as setup_env.sh; used because GPU hosts have no /usr/bin/python3.11.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# != 2 || ! $1 =~ ^(hf|vllm|sglang)$ ]]; then
    echo "Usage: $0 hf|vllm|sglang NEW_VENV" >&2
    exit 2
fi
engine=$1
venv=$2
[[ -e $venv ]] && { echo "Use a new virtual environment path: $venv" >&2; exit 2; }
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
mkdir -p "$TMPDIR"
uv python install 3.11
uv venv --python 3.11 "$venv"
uv pip install --python "$venv/bin/python" pip==25.2  # job_common.sh calls python -m pip
uv pip install --python "$venv/bin/python" --prerelease=disallow -r "$here/requirements/$engine.txt"
uv pip check --python "$venv/bin/python"
uv pip freeze --python "$venv/bin/python" > "$venv/phase2a.freeze.txt"
"$venv/bin/python" --version
