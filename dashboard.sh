#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

cleanup() {
    echo "Shutting down..."
    kill $BACKEND_PID $FRONTEND_PID 2>/dev/null
    wait $BACKEND_PID $FRONTEND_PID 2>/dev/null
    exit 0
}
trap cleanup INT TERM

# Backend
.venv/bin/python server/run.py &
BACKEND_PID=$!

# Frontend
cd dashboard && npm run dev &
FRONTEND_PID=$!

echo ""
echo "  Dashboard: http://localhost:5173"
echo "  Backend:   http://localhost:8420"
echo ""

wait
