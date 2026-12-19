#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
py="${PYTHON:-python}"
if [[ -z "${PYTHON:-}" && -x .venv-rca/bin/python ]]; then py=.venv-rca/bin/python; fi
if [[ ! -f rca_fast_v5/rca_6h/cluster.py || ! -f rca_ml_v2/ingest.py ]]; then
 echo 'Распакуйте rca_insight рядом с rca_fast_v5 и rca_ml_v2' >&2
 exit 1
fi
if [[ "${1:-}" = --restore ]]; then
 exec "$py" -B -c 'import sys; sys.path.insert(0,"rca_insight"); import live; live.restore()'
fi
"$py" -B -c 'import tkinter,yaml' || { echo "Проверьте Tk и PyYAML. В Arch пакет tk устанавливается через pacman." >&2; exit 1; }
exec "$py" -B rca_insight/app.py "$@"
