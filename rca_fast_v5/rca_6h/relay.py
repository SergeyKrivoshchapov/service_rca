"""Private OTLP queue. A chunk leaves memory only after acknowledgement from the notebook."""

import gzip, os, threading, hmac, time, struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import deque

queue = deque()
lock = threading.Condition()
seq = used = rejects = 0


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def pull(self, ack):
        global used
        # The client only advances ack after SQLite COMMIT. Replaying a lost
        # response with the same ack must never remove unseen packets.
        with lock:
            if ack > seq or ack < (queue[0][0]-1 if queue else seq):
                return self.reply(409)
            while queue and queue[0][0] <= ack:
                used -= len(queue.popleft()[1])
            lock.wait_for(lambda: bool(queue) or rejects, timeout=0.6)
            if queue and len(queue)<8 and used<262144:
                lock.wait_for(lambda: len(queue)>=8 or used>=262144, timeout=.08)
            size=0
            batch=[]
            for n,body,ts in queue:
                if batch and (len(batch)>=128 or size+len(body)>2097152):
                    break
                batch.append((n,body,ts))
                size+=len(body)
            depth,total,dropped=len(queue),used,rejects
        # Payload length is explicit, never split a gzip member.
        payload=b"".join(struct.pack("!QdI",n,ts,len(body))+body for n,body,ts in batch)
        self.send_response(200)
        for k,v in (("X-Queue",depth),("X-Bytes",total),("X-Rejects",dropped),
                    ("X-Count",len(batch)),("Content-Length",len(payload))):
            self.send_header(k,str(v))
        self.send_header("Content-Type","application/octet-stream")
        self.end_headers()
        if payload:self.wfile.write(payload)

    def log_message(self, *args):
        pass

    def reply(self, code, body=b"", seq=None):
        if code>=400:self.close_connection=True
        self.send_response(code)
        if seq is not None:
            self.send_header("X-Seq", str(seq))
        self.send_header("X-Rejects", str(rejects))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        return hmac.compare_digest(self.headers.get("X-RCA", ""), os.environ["TOKEN"])

    def do_GET(self):
        if not self.authorized():
            return self.reply(403)
        if self.path != "/next":
            return self.reply(404)
        with lock:
            part = queue[0] if queue else None
        if not part:
            return self.reply(204)
        self.reply(200, part[1], part[0])

    def do_POST(self):
        global seq, used, rejects
        if not self.authorized():
            return self.reply(403)
        if self.path.startswith("/pull/"):
            return self.pull(int(self.path.split("/")[-1]))
        if self.path.startswith("/ack/"):
            with lock:
                if queue and str(queue[0][0]) == self.path[5:]:
                    used -= len(queue.popleft()[1])
            return self.reply(200, b"{}")
        if self.path != "/v1/traces":
            return self.reply(404)
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            buf = bytearray()
            while True:
                n = int(self.rfile.readline(128).split(b";", 1)[0], 16)
                if n == 0:
                    self.rfile.readline(1024)
                    break
                if len(buf) + n > 16777216:
                    with lock:
                        rejects += 1
                    return self.reply(413)
                buf.extend(self.rfile.read(n))
                if self.rfile.read(2) != b"\r\n":
                    return self.reply(400)
            body = bytes(buf)
            size = len(body)
        else:
            size = int(self.headers.get("Content-Length", "-1"))
            body = self.rfile.read(size) if 0 < size <= 16777216 else b""
        if not 0 < size <= 16777216:
            with lock:
                rejects += 1
            return self.reply(413)
        if len(body) != size:
            return self.reply(400)
        if self.headers.get("Content-Encoding", "").lower() != "gzip":
            body = gzip.compress(body, 1)
        with lock:
            if used + len(body) > 80 * 1024**2:
                rejects += 1
                return self.reply(503)
            seq += 1
            queue.append((seq, body, time.time()))
            lock.notify_all()
            used += len(body)
        self.reply(200, b"{}")


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 4318), Handler).serve_forever()
