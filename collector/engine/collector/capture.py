import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)
    if not path.name.endswith(".gz"):
        syncdir(path.parent)


def syncdir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def dump(path, obj):
    save(
        path,
        (
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode(),
    )


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Cache:
    def __init__(self, path, offline=False):
        self.path, self.offline = path, offline

    def request(self, route, params, get):
        key = json.dumps([route, params], sort_keys=True, ensure_ascii=False)
        path = self.path / (hashlib.sha256(key.encode()).hexdigest() + ".json.gz")
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as file:
                record = json.load(file)
            if record["route"] != route or record["params"] != params:
                raise ValueError(f"Ошибка ключа кэша {path}")
            return record["body"]
        if self.offline:
            raise ValueError(f"Нет сохранённого ответа {route} {params}")
        body = get()
        record = dict(route=route, params=params, body=body)
        save(
            path,
            gzip.compress(
                json.dumps(record, ensure_ascii=False).encode(), compresslevel=2
            ),
        )
        return body
