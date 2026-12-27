#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# The paper evaluator dispatches each job to its own vendored lmms-eval.
lightweight=false
for arg in "$@"; do
    if [[ $arg == --lightweight ]]; then lightweight=true; fi
done
if ! $lightweight; then
    exec python3 -u -m vtcbench "$@"
fi
case ${1:-} in
    --help|-h|--list|--analyze|--archive) exec python3 -m vtcbench "$@" ;;
esac
# Each backend imports a different version of Transformers.
for ((i = 1; i <= $#; i++)); do
    arg=${!i}
    next=$((i+1))
    if [[ $arg == --backend ]]; then
        backend=${!next:-}
    elif [[ $arg == --backend=* ]]; then
        backend=${arg#*=}
    else
        continue
    fi
    case $backend in
        llava) exec bash llava-env.sh "$@" ;;
        all) exec python3 -m vtcbench "$@" ;;
    esac
done
if [[ -z ${VTC_PYTHON:-} ]]; then
    [[ -x .venv/bin/python ]] || python3 -m venv .venv
    VTC_PYTHON=.venv/bin/python
    if ! cmp -s requirements.txt .venv/vtc-requirements.txt; then
        "$VTC_PYTHON" -m pip install -q -r requirements.txt
        cp requirements.txt .venv/vtc-requirements.txt
    fi
fi
# The DART fork imports private symbols missing from stock Transformers.
root="$PWD/external/DART/Qwen2-VL"
export PYTHONPATH="$root/transformers/src:$root${PYTHONPATH:+:$PYTHONPATH}"
export DART_DOWNSAMPLE=true
exec "$VTC_PYTHON" -u -m vtcbench "$@"
