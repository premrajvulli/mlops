#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true
test -e runs/tracking.db || { echo 'Train one model first.'; exit 1; }
exec mlflow server --backend-store-uri sqlite:///runs/tracking.db --host 127.0.0.1 --port 5051 --workers 1
