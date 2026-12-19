#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python - <<'PY'
from pathlib import Path
import os, tempfile, shlex
app=Path.cwd()/'launch.sh'
dest=Path(os.environ.get("XDG_DATA_HOME") or Path.home()/'.local/share')/'applications'
dest.mkdir(exist_ok=True,parents=True)
p=dest/'otel-rca-insight.desktop'
if p.exists() and 'X-RCA-Desktop=true' not in p.read_text():
    raise SystemExit('Файл ярлыка уже занят')
def quote(s):
    return '"'+str(s).replace('\\','\\\\\\\\').replace('"','\\"').replace('%','%%').replace('$','\\$').replace(chr(96),'\\'+chr(96))+'"'
with tempfile.NamedTemporaryFile(mode='w',dir=dest,delete=False) as t:
    t.write('[Desktop Entry]\nType=Application\nName=RCA Insight\nX-RCA-Desktop=true\nIcon=network-workgroup\nCategories=Development;\nTerminal=false\nExec=/bin/bash '+quote(app)+'\n')
Path(t.name).replace(p)
print(p)
PY
