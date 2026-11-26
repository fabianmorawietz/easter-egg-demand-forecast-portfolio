#!/bin/zsh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$PROJECT_DIR/.venv-dashboard/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "Dashboard-Umgebung fehlt."
  echo "Bitte zuerst im Projektordner ausführen:"
  echo "python -m venv .venv-dashboard"
  echo ".venv-dashboard/bin/python -m pip install -r dashboard/requirements.txt"
  exit 1
fi

cd "$PROJECT_DIR"
exec "$PYTHON" -m streamlit run dashboard/app.py
