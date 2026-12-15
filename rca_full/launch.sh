#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
py=.venv-rca/bin/python
if [[ ! -x "$py" ]]; then py=python3; fi
if ! docker info >/dev/null 2>&1; then
    sudo systemctl start docker
fi
exec "$py" rca_full/run.py "$@"
