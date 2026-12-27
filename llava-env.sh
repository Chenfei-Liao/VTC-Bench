#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
venv="${XDG_CACHE_HOME:-$HOME/.cache}/vtcbench-llava-4471"
py="$venv/bin/python"
if [[ ! -x $py ]]; then
    python3 -m venv "$venv"
fi
if ! cmp -s requirements-llava.txt "$venv/vtc-requirements.txt"; then
    "$py" -m pip install -q -r requirements-llava.txt
    cp requirements-llava.txt "$venv/vtc-requirements.txt"
fi
export PYTHONPATH="$PWD/external/EffiVLM-Bench${PYTHONPATH:+:$PYTHONPATH}"
exec "$py" -u -m vtcbench --lightweight "$@"
