import gzip
import json
import struct
import time
from http.client import HTTPConnection, HTTPException
from urllib.parse import urlsplit
from contextlib import closing

import jaeger_graph as graph


class CaptureInterrupted(RuntimeError):
    pass


HEADER = struct.Struct("!QdI")
FIELDS = tuple(graph.Span.__dataclass_fields__)


def frames(data, count, ack):
    pos = 0
    for i in range(count):
        if pos + HEADER.size > len(data):
            raise CaptureInterrupted("Неполный заголовок OTLP")
        n, arrived, length = HEADER.unpack_from(data, pos)
        pos += HEADER.size
        if n != ack + i + 1 or length == 0 or pos + length > len(data):
            raise CaptureInterrupted(
                f"Разрыв OTLP, ожидался {ack + i + 1}, получен {n}"
            )
        yield n, arrived, data[pos : pos + length]
        pos += length
    if pos != len(data):
        raise CaptureInterrupted("Размер ответа OTLP не совпадает с заголовком")


def commit(con, data, count, ack):
    blocks = []
    latest = first = 0
    for n, arrived, body in frames(data, count, ack):
        if not first:
            first = arrived
        rows = [
            dict({k: getattr(s, k) for k in FIELDS}, t=s.end_ns / 1e9)
            for s in graph.parse(gzip.decompress(body).decode())
        ]
        if rows:
            times = [r["t"] for r in rows]
            hi = max(times)
            if hi > time.time() + 3:
                raise RuntimeError("В спанах время из будущего")
            latest = max(latest, hi)
            blob = gzip.compress(
                json.dumps(
                    rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ).encode(),
                1,
                mtime=0,
            )
            blocks.append(("spans", min(times), hi, blob, len(rows), time.time()))
    if blocks:
        with con:
            con.executemany(
                "insert into packets(kind,lo,hi,body,n,written) values (?,?,?,?,?,?)",
                blocks,
            )
    return ack + count, latest, first, sum(x[4] for x in blocks)


def receive(st, db):
    host = urlsplit(st.tap)
    if host.hostname != "127.0.0.1" or host.scheme != "http":
        raise RuntimeError("Нужен локальный OTLP port-forward")
    ack = errors = 0
    next_log = next_notice = 0
    with (
        closing(db(st.folder)) as con,
        closing(HTTPConnection(host.hostname, host.port, timeout=6)) as http,
        (st.folder / "otlp-health.jsonl").open("a", buffering=1) as log,
    ):
        while not st.stopping.is_set():
            t0 = time.time()
            try:
                http.request("POST", f"/pull/{ack}", b"", {"X-RCA": st.token})
                r = http.getresponse()
                data = r.read()
                if r.status != 200 or int(r.getheader("X-Rejects", "0")):
                    raise CaptureInterrupted(
                        f"OTLP HTTP {r.status}, отклонено {r.getheader('X-Rejects')}"
                    )
                count = int(r.getheader("X-Count"))
                depth = int(r.getheader("X-Queue"))
                pending = int(r.getheader("X-Bytes"))
                errors = 0
            except (OSError, HTTPException) as exc:
                http.close()
                errors += 1
                print(
                    json.dumps(dict(t=time.time(), ack=ack, transport=repr(exc))),
                    file=log,
                )
                if errors >= 3:
                    raise CaptureInterrupted(f"OTLP transport {exc}") from exc
                st.stopping.wait(0.3 * errors)
                continue
            t1 = time.time()
            ack, hi, first, rows = commit(con, data, count, ack)
            now = time.time()
            if hi:
                st.last_span = max(st.last_span, hi)

                if depth == count:
                    st.mark["spans"] = max(st.mark["spans"], st.last_span - 10)
            lag = now - st.last_span
            status = dict(
                t=now,
                ack=ack,
                queue_packets=depth - count,
                queue_bytes=pending,
                received=count,
                rows=rows,
                latest_age_s=round(lag, 3),
                oldest_age_s=round(t1 - first, 3) if first else None,
                pull_ms=round((t1 - t0) * 1000),
                commit_ms=round((now - t1) * 1000),
            )
            st.otlp = status
            if now >= next_log or lag > 15 or depth > count:
                print(json.dumps(status), file=log)
                next_log = now + 5
            if lag > 20 and now >= next_notice:
                print("OTLP, ожидание актуальных спанов", status, flush=True)
                next_notice = now + 10
