import subprocess, time, re

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent / "collector"))
from otel_rca_v2 import iso

SCRIPT = r"""
set -eu
for path in "$@"; do
  test -r "$path/cpu.stat" && test -r "$path/memory.current" && test -r "$path/memory.stat" || continue
  pod=${path##*pod}
  pod=${pod%.slice}
  cpu=0
  inactive=0
  while read -r key value; do
    if [ "$key" = usage_usec ]; then cpu=$value;break;fi
  done <"$path/cpu.stat"
  read -r mem <"$path/memory.current"
  while read -r key value; do
    if [ "$key" = inactive_file ]; then inactive=$value;break;fi
  done <"$path/memory.stat"
  echo "$pod $cpu $mem $inactive"
done
"""


POD = re.compile(
    r"(?:^|-)pod([0-9a-f]{8}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{12})(?:[.]slice)?$"
)
NODE = ["docker", "exec", "otel-control-plane"]


def resolve(paths, state):
    wanted = {p["uid"] for p in state.values()}
    result = {}
    for path in paths.splitlines():
        m = POD.search(path.rsplit("/", 1)[-1])
        if m and m[1].replace("_", "-") in wanted:
            uid = m[1].replace("_", "-")
            if uid in result:
                raise RuntimeError("Неоднозначный путь Pod " + uid)
            result[uid] = path
    return result


def discover(state):
    paths = subprocess.check_output(
        NODE + ["find", "/sys/fs/cgroup", "-type", "d", "-name", "*pod*"],
        text=True,
        timeout=12,
    )
    result = resolve(paths, state)
    print(
        "Найдены cgroup Pod",
        len(result),
        "из",
        len(state),
        "пример",
        next(iter(result.values()), "нет"),
    )
    if not result:
        print("Первые пути внутри узла", paths.splitlines()[:4])
    return list(result.values())


class Counters:
    def __init__(self):
        self.prev = {}
        self.enabled = True
        self.paths = None

    def sample(self, state, resources):
        if not self.enabled:
            return
        try:
            if self.paths is None:
                self.paths = discover(state)
            text = subprocess.check_output(
                NODE + ["sh", "-c", SCRIPT, "rca", *self.paths], text=True, timeout=4
            )
        except (OSError, subprocess.SubprocessError) as e:
            print("Ошибка чтения cgroup", e)
            if self.prev:
                raise
            self.enabled = False
            return
        current = {}
        now = time.monotonic()
        stamp = iso(time.time())
        for line in text.splitlines():
            uid, cpu, mem, cache = line.split()
            current[uid.replace("_", "-")] = (now, int(cpu), int(mem), int(cache))
        if not current:
            if self.prev:
                raise RuntimeError("Исчезли счётчики cgroup")
            self.enabled = False
            print(
                "Не найдены доступные счётчики Pod. Используются исходные метки времени kubelet."
            )
            return
        for name, p in state.items():
            uid = p["uid"]
            if uid not in current or uid not in self.prev:
                continue
            t, cpu, mem, inactive = current[uid]
            prior, c0, *_ = self.prev[uid]
            if t <= prior or cpu < c0:
                continue
            original = resources.get(name)
            resources[name] = dict(
                cpu_nanocores=round(1000 * (cpu - c0) / (t - prior)),
                cpu_time=stamp,
                memory_time=stamp,
                memory_bytes=max(0, mem - inactive),
                usage_usec=cpu,
                memory_current=mem,
                inactive_file=inactive,
                delta_seconds=t - prior,
                kubelet=original,
            )
        self.prev = current


if __name__ == "__main__":
    import monitor
    from protocol import SERVICES

    pods = monitor.pods()
    meter = Counters()
    meter.sample(pods, {})
    time.sleep(1.1)
    out = {}
    meter.sample(pods, out)
    matched = {n.rsplit("-", 2)[0] for n in out}
    missing = set(SERVICES) - matched
    print("CPU и RAM за два чтения", len(set(SERVICES) & matched), "/", len(SERVICES))
    if missing:
        raise SystemExit("Нет данных по " + ", ".join(sorted(missing)))
