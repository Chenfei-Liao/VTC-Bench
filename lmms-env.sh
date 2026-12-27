#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
  dart)
    venv=.venv
    req=requirements.txt
    base="$PWD/external/DART"
    export PYTHONPATH="$base/Qwen2-VL/transformers/src:$base/Qwen2-VL:$base/lmms-eval"
    ;;
  effi)
    venv="${XDG_CACHE_HOME:-$HOME/.cache}/vtcbench-llava-4471"
    req=requirements-llava.txt
    base="$PWD/external/EffiVLM-Bench"
    export PYTHONPATH="$base:$base/lmms-eval"
    ;;
  *) exit 2 ;;
esac
py="$venv/bin/python"
if [[ ! -x $py ]]; then python3 -m venv "$venv"; fi
stamp=$(sha256sum "$req" requirements-lmms.txt lmms-env.sh)
if [[ ! -f $venv/lmms.stamp || $(<"$venv/lmms.stamp") != "$stamp" ]]; then
    "$py" -m pip install -q -r "$req" -r requirements-lmms.txt
    if ! "$py" -c 'import torch, flash_attn' 2>/dev/null; then
        tag=$("$py" -c 'import sys,torch; print(f"cu12torch2.6cxx11abi{str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()}-cp3{sys.version_info.minor}-cp3{sys.version_info.minor}")')
        "$py" -m pip install --no-deps "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+${tag}-linux_x86_64.whl"
        "$py" -c 'import torch, flash_attn'
    fi
    echo "$stamp" > "$venv/lmms.stamp"
fi
exec "$py" -u -m vtcbench.lmms_worker "$2"
