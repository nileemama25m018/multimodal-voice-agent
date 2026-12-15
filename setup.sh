#!/usr/bin/env bash
# One-command setup for the local Mac app, then runs the tests.
#   bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
$PY - <<'PYEOF'
import sys
if not (3, 10) <= sys.version_info[:2] <= (3, 13):
    sys.exit(f"Python 3.10-3.13 needed, found {sys.version.split()[0]}")
PYEOF

[ -d .venv ] || $PY -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo ">> Created .env. Open it and put your GOOGLE_API_KEY in it."
fi

echo ">> Running tests (no API key or GPU needed)"
python -m pytest -q

cat <<'MSG'

Setup done. Next:
  Local app (separate stages):   python -m apps.bot          then open http://localhost:7860
  Gemini Live app:               python -m apps.bot_live     then open http://localhost:7860
  Phase 2 benchmark:             python -m benchmarks.bench_frames
  GPU server (needs a GPU):      see README.md, section "GPU server"
MSG
