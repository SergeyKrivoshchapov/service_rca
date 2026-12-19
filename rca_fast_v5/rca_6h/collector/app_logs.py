"""Bounded Kubernetes log reads and pseudonymized events."""

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import gzip, hashlib, json, re, time
from datetime import datetime
import monitor
from capture import dump, save
import subprocess
from contextlib import closing
from otel_rca_v2 import iso
from protocol import SERVICES


STAMP = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)\s(.*)$")
LEVEL = re.compile(r"\b(trace|debug|info|warn(?:ing)?|error|fatal|panic|critical)\b", re.I)
IDS = {
    k: re.compile(r"(?i)\b" + k + r'[_\-.]?id\b["\s:=]+([0-9a-f]{' + str(n) + r"})\b")
    for k, n in [("trace", 32), ("span", 16)]
}
TOKEN = re.compile(r"https?://\S+|\S+@\S+|[a-z0-9_./:-]+", re.I)
WORDS = {
    "timeout",
    "exception",
    "refused",
    "reset",
    "failed",
    "error",
    "unavailable",
    "denied",
    "cancelled",
    "retry",
    "deadline",
    "panic",
    "warning",
    "critical",
    "disconnected",
    "connection",
    "invalid",
    "started",
    "listening",
    "request",
    "response",
    "get",
    "post",
    "rpc",
    "grpc",
    "kafka",
}


def parse(line):
    m = STAMP.match(line)
    if not m:
        raise ValueError("Нет UTC-времени перед записью Kubernetes")
    stamp, frac, zone, body = m.groups()
    sec = int(datetime.fromisoformat(stamp + zone.replace("Z", "+00:00")).timestamp())
    ts = sec * 10**9 + int((frac or "").ljust(9, "0"))
    # Hash a normalized template, never write original text or arbitrary field values.
    ids = {k + "_id": v.group(1).lower() for k, p in IDS.items() if (v := p.search(body))}
    data = {}
    if body.startswith("{"):
        try:
            data = json.loads(body)
        except ValueError:
            pass
    if not isinstance(data, dict):
        data = {}
    msg = str(data.get("msg", data.get("message", data.get("body", body))))
    level = LEVEL.search(str(data.get("level", data.get("severity", body))))
    severity = level.group().upper().replace("WARNING", "WARN") if level else "UNKNOWN"
    if severity == "UNKNOWN" and isinstance(data.get("level"), int):
        severity = {10: "TRACE", 20: "DEBUG", 30: "INFO", 40: "WARN", 50: "ERROR", 60: "FATAL"}.get(
            data["level"], "UNKNOWN"
        )
    tokens = [w if w.isalpha() and len(w) < 32 else "<*>" for w in TOKEN.findall(msg.lower())[:128]]
    # Keep token order for later clustering without preserving text values.
    skeleton = [
        w if w in WORDS or w == "<*>" else hashlib.sha256(w.encode()).hexdigest()[:12]
        for w in tokens
    ]
    template = hashlib.sha256(" ".join(tokens).encode()).hexdigest()[:24]
    return dict(
        time_ns=ts,
        severity=severity,
        template=template,
        skeleton=skeleton,
        keywords=sorted(WORDS.intersection(tokens)),
        **ids,
    )


def roster(pods):
    out = {}
    for name, p in pods.items():
        s = name.rsplit("-", 2)[0]
        if s not in SERVICES:
            continue
        if s in out or len(p["containers"]) != 1:
            raise RuntimeError("Неоднозначный Pod " + s)
        out[s] = dict(
            service=s,
            pod=name,
            uid=p["uid"],
            node=p["node"],
            namespace=p["namespace"],
            container=p["containers"][0],
            restarts=p["restarts"],
            ip=p.get("ip"),
            image=p.get("images", []),
        )
    return out



def _lines(args):
    import os, selectors
    from control import PREFIX
    from otlp_batch import CaptureInterrupted
    deadline = time.monotonic() + 10
    p = subprocess.Popen([*PREFIX, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         stdin=subprocess.DEVNULL)
    tail = bytearray()
    err = b""
    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise CaptureInterrupted("Таймаут чтения логов " + args[1])
        return left
    try:
        with selectors.DefaultSelector() as sel:
            for pipe in (p.stdout, p.stderr):
                sel.register(pipe, selectors.EVENT_READ)
            while sel.get_map():
                for key, _ in sel.select(remaining()):
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        sel.unregister(key.fileobj)
                        continue
                    if key.fileobj is p.stderr:
                        err = (err + chunk)[-500:]
                        continue
                    parts = chunk.split(b"\n")
                    tail.extend(parts[0])
                    if len(tail) > 16 * 1024**2:
                        raise CaptureInterrupted("Строка логов больше 16 МиБ " + args[1])
                    if len(parts) > 1:
                        yield tail.decode("utf8", "replace")
                        for part in parts[1:-1]:
                            yield part.decode("utf8", "replace")
                        tail = bytearray(parts[-1])
        if p.wait(timeout=remaining()):
            raise CaptureInterrupted("kubectl logs " + args[1] + " " + err.decode(errors="replace"))
        if tail:
            raise CaptureInterrupted("Оборванная строка логов " + args[1])
    except subprocess.TimeoutExpired as e:
        raise CaptureInterrupted("Таймаут kubectl logs " + args[1]) from e
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
        p.stdout.close()
        p.stderr.close()


def fetch(item, start, end, previous=False):
    args = [
        "logs",
        item["pod"],
        "-c",
        item["container"],
        "--timestamps=true",
        "--tail=-1",
        "--since-time=" + iso(start - 1),
    ]
    if previous:
        args.append("--previous")
    rows = []
    with closing(_lines(args)) as lines:
        for i, line in enumerate(lines):
            if not line:
                continue
            row = parse(line)
            if start * 10**9 <= row["time_ns"] < end * 10**9:
                rows.append(
                    dict(
                        row,
                        service=item["service"],
                        pod=item["pod"],
                        uid=item["uid"],
                        container=item["container"],
                        previous=previous,
                        line=i,
                    )
                )
    return rows
