#!/usr/bin/env bash
# Synthetic integration only. Never writes to campaigns_rca.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
temp=$(mktemp -d)
echo "Синтетические данные для проверки кода в $temp"
(cd rca_6h && python -u - "$temp" <<'PY'
import sys, test_fast
test_fast.simulate(test_fast.Path(sys.argv[1]),False)
PY
)
python run.py evaluate --campaign "$temp" --features "$temp/features" --out "$temp/check" --epochs 1 --seeds 42 --repeats 1 --no-stress
python run.py fine --campaign "$temp" --out "$temp/fine"
python - "$temp" <<'PY'
import csv,sys
from pathlib import Path
base=Path(sys.argv[1])
with (base/'check/summary.csv').open() as f:
    methods={row['method'] for row in csv.DictReader(f)}
assert len(methods)==11 and 'diagfusion_otel' in methods,methods
with (base/'fine/index.csv').open() as f:
    assert len(list(csv.DictReader(f)))==1296
print('Проверено 11 методов и 1296 отрезков на искусственных данных')
PY
