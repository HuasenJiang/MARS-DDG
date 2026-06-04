#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -B train_skempi_v2.py "$@"
