import paths
from paths import STATE, PROJECT, HERE
from pathlib import Path
import tempfile, threading, queue, json, time, subprocess, sys, traceback, math, contextlib
import timing as tm
import runtime, monitor, cluster, telemetry, stream, app_logs
from control import forward, command
from protocol import SERVICES, DELAYS


class Cancelled(Exception):
    pass


def weights(path=None):
    if path:
        return Path(path).resolve()
    root = PROJECT / "results/rca_ml_v2"
    candidates = [f for f in root.glob("train-*/run.json") if f.is_file()]
    if not candidates:
        raise RuntimeError("Нет завершённого обучения в results/rca_ml_v2 (сначала переобучите без k6)")
    return max(candidates, key=lambda f: f.stat().st_mtime).parent


class Session:
    def __init__(self, model=None):
        self.model = model
        self.out = queue.Queue()
        self.commands = queue.Queue()
        self.quit = threading.Event()
        self.answers = queue.Queue()
        self.pending = False
        self.active = None

    def emit(self, *e):
        self.out.put(e)

    def status(self, s):
        self.emit("status", s)

    def check(self):
        if self.quit.is_set():
            raise Cancelled()

    def work(self):
        try:
            with runtime.lock():
                if (PROJECT / "campaigns_rca/stable_v5/active.json").exists():
                    raise RuntimeError(
                        "Осталась активная сессия stable_v5. Завершите её через сборщик перед подключением."
                    )
                self.status("Подключение к kind-otel")
                uid = runtime.boot()
                STATE.mkdir(parents=True, exist_ok=True)
                cluster.restore(STATE, uid)
                self.check()
                folder = weights(self.model)
                self.emit("weights", folder.name)
                with tempfile.TemporaryDirectory(dir=STATE, prefix="live-") as tmp:
                    with (STATE / "inference.log").open("w") as log:
                        self.process = subprocess.Popen(
                            [
                                sys.executable,
                                "-B",
                                str(HERE / "predict.py"),
                                str(folder),
                                tmp,
                            ],
                            text=True,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=log,
                        )
                        try:
                            threading.Thread(target=self.reader, daemon=True).start()
                            self.status("Проверка весов и схемы признаков")
                            while True:
                                self.check()
                                try:
                                    response = self.answers.get(timeout=0.25)
                                except queue.Empty:
                                    continue
                                if not response.get("ready"):
                                    raise RuntimeError(
                                        response.get("fatal", "Ошибка загрузки")
                                    )
                                break
                            self.session(uid, Path(tmp))
                        finally:
                            self.process.terminate()
                            try:
                                self.process.wait(4)
                            except subprocess.TimeoutExpired:
                                self.process.kill()
                                self.process.wait()
        except Cancelled:
            pass
        except Exception as e:
            traceback.print_exc()
            self.emit("error", str(e) or repr(e))
        finally:
            self.emit("done")

    def reader(self):
        try:
            for line in self.process.stdout:
                self.answers.put(json.loads(line))
        finally:
            self.answers.put(
                dict(
                    fatal="Процесс моделей завершился. Проверьте "
                    + str(STATE / "inference.log")
                )
            )

    def session(self, uid, folder):
        tm.select(True)
        self.status("Проверка готовности приложений")
        monitor.guard(folder, 5)
        from memory import spare

        if spare() < 1536:
            raise RuntimeError("Для запуска необходимо освободить 1536 МиБ памяти")
        runtime.ready(list(SERVICES) + ["kafka", "astronomy-db", "valkey-cart"])
        self.check()
        settings = cluster.inspect()
        self.check()
        self.status("Подключение OTLP и запуск k6")
        try:
            self.owner, token = cluster.setup(STATE, uid, settings, 7200, cluster.RATES)
            with contextlib.ExitStack() as stack:
                url = stack.enter_context(forward("svc/prometheus", 9090))
                tap = stack.enter_context(forward("pod/rca-tap", 4318))
                st = stack.enter_context(stream.Stream(folder, url, tap, token))
                self.status("Проверка метрик Prometheus")

                def check():
                    self.check()
                    st.check()

                telemetry.verify(url, check=check)
                self.status("Сбор нормы и первого окна")
                try:
                    self.loop(st)
                finally:
                    if self.active:
                        self.off()
        finally:
            self.status("Восстановление конфигурации v5")
            cluster.restore(STATE, uid)
            self.emit("off")

    def off(self):
        self.status("Снятие воздействия")
        cluster.remove(cluster.CHAOS, cluster.NAME, self.owner)
        self.active = None
        self.emit("off")
        self.status("Сбой снят • обновление рейтингов продолжается")

    def on(self, service, variant, st):
        if (
            service not in SERVICES
            or variant not in (*DELAYS, "partition")
            or self.active
        ):
            raise ValueError("Недопустимый сценарий")
        from memory import spare

        if spare() < 1024:
            raise RuntimeError(
                "Недостаточно свободной памяти для безопасного воздействия"
            )
        state = monitor.pods()
        if app_logs.roster(state) != st.roster:
            raise RuntimeError("Изменился состав Pod")
        if json.loads(command("get", cluster.CHAOS, "-o", "json"))["items"]:
            raise RuntimeError("В namespace уже есть NetworkChaos")
        job = dict(
            source=service,
            variant=variant,
            cohort="outage" if variant == "partition" else "delay",
            duration=570,
        )
        self.status("Ожидание AllInjected")
        try:
            cluster.apply(self.owner, job, state)
        except Exception:
            cluster.remove(cluster.CHAOS, cluster.NAME, self.owner)
            raise
        self.active = (service, variant, time.time())
        self.emit("on", *self.active)
        self.status("Воздействие подтверждено Chaos Mesh")

    def loop(self, st):
        a = math.ceil(time.time())
        last, checked = 0, 0
        ready = False
        while not self.quit.wait(0.2):
            st.check()
            now = time.time()
            if now - st.t0 > 7200:
                raise RuntimeError("Сеанс завершён через 2 ч. Подключитесь снова.")
            if self.active and now - checked >= 3:
                checked = now
                if now - self.active[2] >= 570 or not cluster.injected(self.owner):
                    self.off()
            try:
                cmd = self.commands.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd:
                if cmd[0] == "explain":
                    self.process.stdin.write(json.dumps(cmd[1]) + "\n")
                    self.process.stdin.flush()
                elif cmd[0] == "stop":
                    if self.active:
                        self.off()
                elif ready and not self.active:
                    self.on(*cmd, st)
            try:
                r = self.answers.get_nowait()
            except queue.Empty:
                r = None
            if r and "explanation" in r:
                self.emit("analysis", r)
            elif r:
                self.pending = False
                if "fatal" in r:
                    raise RuntimeError(r["fatal"])
                if "error" in r:
                    self.emit("warn", r["error"])
                else:
                    self.emit("result", r)
                    if not ready and not r["issues"]:
                        ready = True
                        self.emit("ready")
                        self.status("Готово • выберите сервис на графе")
            end = int(min(st.mark.values())) - 1
            if end < a + 180:
                self.emit("warm", a + 180 - end)
            elif not self.pending and end >= last + 8:
                self.process.stdin.write(json.dumps([a, end - 60]) + "\n")
                self.process.stdin.flush()
                self.pending = True
                last = end
                self.emit("computing", end)


def restore():
    with runtime.lock():
        if (STATE / "active.json").exists():
            cluster.restore(STATE, runtime.boot())
        print("Откат приложения завершён")
