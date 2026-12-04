#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
test -d .venv || python3 -m venv .venv
source .venv/bin/activate
if [ ! -f .venv/phyto_installed_v3 ]; then
 python -m pip install --upgrade pip
 python -m pip install -r requirements-api.txt
 touch .venv/phyto_installed_v3
fi
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2
echo 'Open http://localhost:8501 once the server is ready.'
exec python -m uvicorn api.main:app --host 127.0.0.1 --port 8501
