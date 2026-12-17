#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  smoke)
    python -m unittest discover -s tests -v
    python -m rct.sample synthetic data/synthetic
    python -m rct run data/synthetic --smoke --epochs 3 --bootstrap 30 --device cpu --out "runs/smoke-$(date +%Y%m%d-%H%M%S)"
    ;;
  web)
    python -m rct.sample web data/web
    python -m rct audit data/web --images --out runs/web
    ;;
  prepare)
    root="${2:-data/RCT}"
    python -m rct inspect "$root"
    if [[ ! -f "$root/frames.csv" ]]; then
      if [[ ! -f data/web/frames.csv ]]; then python -m rct.sample web data/web --force-only; fi
      python -m rct index "$root" --reference data/web/frames.csv
    else
      echo "Using existing manifest. Verify its source and units before training."
    fi
    python -m rct audit "$root" --images --out runs/audit
    ;;
  *)
    echo "Usage: bash run.sh {smoke|web|prepare [data/RCT]}" >&2
    exit 2
esac
