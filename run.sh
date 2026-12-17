#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} == smoke ]]; then
    python -m unittest -v test_touch
else
    python -u main.py "$@"
fi
