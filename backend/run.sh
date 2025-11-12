#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export UVICORN_LOG_LEVEL=${UVICORN_LOG_LEVEL:-info}

uvicorn backend.app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --log-level "$UVICORN_LOG_LEVEL"
