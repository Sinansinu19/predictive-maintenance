#!/bin/sh
set -eu

uvicorn src.api:app --host 127.0.0.1 --port 8000 &
API_PID=$!

streamlit run app.py \
    --server.port "${PORT:-80}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --browser.gatherUsageStats false &
UI_PID=$!

cleanup() {
    kill -TERM "$UI_PID" "$API_PID" 2>/dev/null || true
    wait "$UI_PID" "$API_PID" 2>/dev/null || true
}

trap cleanup TERM INT

wait "$UI_PID"
