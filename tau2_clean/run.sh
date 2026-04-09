#!/usr/bin/env bash
set -e

echo ""
echo "  τ²-bench Demo"
echo "  ─────────────"

# Check Python
if ! command -v python3 &>/dev/null; then
    echo "  ERROR: python3 not found"
    exit 1
fi

# Install deps quietly, only if missing
python3 -c "import flask, anthropic, openai" 2>/dev/null || {
    echo "  Installing dependencies (one-time)..."
    pip install flask anthropic openai -q
}

echo "  Open: http://localhost:5001"
echo ""
python3 app.py
