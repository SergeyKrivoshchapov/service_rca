#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root/.."
py="${PYTHON:-python}"
if [[ -x .venv-rca/bin/python && -z "${PYTHON:-}" ]];then py=.venv-rca/bin/python;fi
"$py" -c 'import yaml' || { echo "Установите PyYAML в используемое окружение";exit 1; }
exec "$py" "$root/run.py" collect "$@"
