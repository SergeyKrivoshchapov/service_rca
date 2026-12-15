"""Local kind-otel only. Reversible changes to the shared flag file."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import hashlib
import json
import re
import selectors
import subprocess as sp
import time
from urllib.request import build_opener, ProxyHandler, Request

from capture import dump, save, load
from scenarios import activate, require_neutral, TARGET, PRODUCT

PREFIX = ["kubectl","--context","kind-otel","-n","otel-demo"]
FILE = "/app/data/demo.flagd.json"
HTTP = build_opener(ProxyHandler({}))


def command(*args, data=None, timeout=20):
    p=sp.run([*PREFIX,*args],input=data or b"",stdout=sp.PIPE,stderr=sp.PIPE,timeout=timeout)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace")[-500:])
    return p.stdout


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_url(url, obj=None):
    req=Request(url, None if obj is None else json.dumps(obj).encode(),
                {"Content-Type":"application/json"})
    with HTTP.open(req,timeout=5) as response:
        return json.load(response)


def stop(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=3)
        except sp.TimeoutExpired:
            p.kill()
            p.wait()


def first_line(p):
    with selectors.DefaultSelector() as sel:
        sel.register(p.stdout,selectors.EVENT_READ)
        if not sel.select(20):
            raise RuntimeError("Нет ответа kubectl за 20 секунд")
        return p.stdout.readline().decode(errors="replace").strip()


@contextmanager
def forward(resource,remote):
    p=sp.Popen([*PREFIX,"port-forward","--address","127.0.0.1",resource,f":{remote}"],
               stdout=sp.PIPE,stderr=sp.STDOUT,start_new_session=True)
    try:
        line=first_line(p)
        match=re.search(r"127\.0\.0\.1:(\d+) ->",line)
        if not match:
            raise RuntimeError(f"port-forward {resource}: {line}")
        # Drain kubectl's connection log to prevent pipe backpressure.
        import threading
        threading.Thread(target=drain,args=(p.stdout,),daemon=True).start()
        yield f"http://127.0.0.1:{match[1]}"
    finally:
        stop(p)


def drain(pipe):
    for _ in pipe:
        pass
    pipe.close()


@contextmanager
def ports():
    with ExitStack() as stack:
        prom=stack.enter_context(forward("svc/prometheus",9090))
        jaeger=stack.enter_context(forward("deployment/jaeger",16686))+"/jaeger/ui/api/v3"
        ofrep=stack.enter_context(forward("deployment/flagd",8016))
        yield prom,jaeger,ofrep


def sidecar(pod):
    return ["exec","-i",pod,"-c","flagd-ui","--","sh","-c"]


def get_pod():
    obj=json.loads(command("get","pods","-o","json"))
    matches=[p for p in obj["items"] if not p["metadata"].get("deletionTimestamp")
             and p["metadata"]["name"].startswith("flagd-")
             and {"flagd-ui","flagd"} <= {c["name"] for c in p["spec"]["containers"]}]
    if len(matches)!=1:
        raise RuntimeError("Ожидался один pod flagd с контейнером flagd-ui")
    return matches[0]["metadata"]["name"]


# The remote shell owns a time-limited lease. The controller can restore earlier.
# No user input is interpolated into shell commands.
LEASE = r"""
set -eu
f=$1
old=$2
new=$3
ttl=$4
umask 077
dir=/app/data/.rca-lease-$5
mkdir "$dir" || exit 21
hash() { sha256sum "$f" | cut -d' ' -f1; }
cleanup() {
  if [ -f "$dir/orig" ] && [ "$(hash)" = "$new" ]; then
    cp "$dir/orig" "$dir/back" && mv "$dir/back" "$f" || return 1
  fi
  rm -f "$dir/orig" "$dir/next"
  rmdir "$dir"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
cat > "$dir/next"
[ "$(sha256sum "$dir/next" | cut -d' ' -f1)" = "$new" ]
[ "$(hash)" = "$old" ]
cp "$f" "$dir/orig"
chmod "$(stat -c %a "$f")" "$dir/next"
mv "$dir/next" "$f"
echo ARMED
while [ "$ttl" -gt 0 ] && [ "$(hash)" = "$new" ]; do
  sleep 1
  ttl=$((ttl-1))
done
"""
RESTORE = r"""
set -eu
f=$1
tmp=$(mktemp /app/data/.restore.XXXXXX)
trap 'rm -f "$tmp"' EXIT
cat > "$tmp"
[ "$(sha256sum "$tmp" | cut -d' ' -f1)" = "$3" ]
now=$(sha256sum "$f" | cut -d' ' -f1)
[ "$now" != "$3" ] || exit 0
[ "$now" = "$2" ] || { echo "Конфигурация изменена извне, проверьте UI" >&2; exit 22; }
chmod "$(stat -c %a "$f")" "$tmp"
mv "$tmp" "$f"
"""


class Flags:
    def __init__(self,url):
        self.pod=get_pod()
        self.url=url
        self.original=self.read()
        self.cfg=json.loads(self.original)
        require_neutral(self.cfg)
        command(*sidecar(self.pod),'set -e; test -w "$1"; test -w /app/data; for c in sha256sum cut mktemp cp sleep chmod stat mv; do command -v "$c"; done','sh',FILE)

    def read(self):
        return command(*sidecar(self.pod),'cat "$1"','sh',FILE)

    def verify(self,key,variant,product=PRODUCT):
        deadline=time.monotonic()+15
        last=""
        while True:
            try:
                obj=read_url(self.url+"/ofrep/v1/evaluate/flags/"+key,
                             {"context":{"targetingKey":"rca-probe","product_id":product}})
                expected=self.cfg["flags"][key]["variants"][variant]
                if (obj.get("variant")==variant and obj.get("value")==expected
                        and "errorCode" not in obj):
                    return
                last=str((obj.get("variant"),obj.get("errorCode")))
            except (OSError,ValueError) as e:
                last=str(e)
            if time.monotonic()>=deadline:
                raise RuntimeError(f"flagd не подтвердил {key}={variant}: {last}")
            time.sleep(.5)

    def validate(self,jobs):
        for j in jobs:
            activate(self.cfg,j)
        for key in sorted({j["scenario"] for j in jobs}|({"emitRawPii"} & self.cfg["flags"].keys())):
            self.verify(key,"off")

    @contextmanager
    def enabled(self,job,root,seconds):
        key=job["scenario"]
        changed=json.dumps(activate(self.cfg,job),ensure_ascii=False).encode()
        if self.read()!=self.original:
            raise RuntimeError("Состояние flagd изменилось до запуска")
        save(root/"original.json",self.original)
        dump(root/"lease.json",dict(pod=self.pod,old=digest(self.original),new=digest(changed),flag=key))
        proc=None
        try:
            proc=sp.Popen([*PREFIX,*sidecar(self.pod),LEASE,"sh",FILE,digest(self.original),
                           digest(changed),str(seconds+60),root.name],stdin=sp.PIPE,stdout=sp.PIPE,
                          stderr=sp.STDOUT,start_new_session=True)
            proc.stdin.write(changed)
            proc.stdin.close()
            line=first_line(proc)
            if line!="ARMED":
                raise RuntimeError("Не удалось включить сценарий: "+line)
            self.verify(key,job["variant"])
            if key==TARGET:
                self.verify(key,"off","different-product")
            yield proc
        finally:
            try:
                reset(root)
                self.verify(key,"off")
            finally:
                if proc:
                    try:
                        proc.wait(timeout=4)
                    except sp.TimeoutExpired:
                        stop(proc)
                    proc.stdout.close()


def reset(root):
    data=load(root/"lease.json")
    original=(root/"original.json").read_bytes()
    if digest(original)!=data["old"] or not re.fullmatch(r"flagd-[a-z0-9-]+",data["pod"]):
        raise ValueError("Некорректная резервная копия")
    if get_pod()!=data["pod"]:
        raise RuntimeError("Pod flagd заменён. Проверьте состояние флагов в UI.")
    for attempt in range(3):
        try:
            command(*sidecar(data["pod"]),RESTORE,"sh",FILE,data["new"],data["old"],data=original)
            if command(*sidecar(data["pod"]),'cat "$1"','sh',FILE)!=original:
                raise RuntimeError("Проверка отката не прошла")
            return
        except (OSError,RuntimeError,sp.TimeoutExpired):
            if attempt==2:
                raise
            time.sleep(1)
