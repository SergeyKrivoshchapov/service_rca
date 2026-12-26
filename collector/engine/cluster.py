import json, time, secrets, yaml
from pathlib import Path
from control import command
from protocol import SERVICES, DELAYS
import monitor, telemetry, app_logs
from capture import dump, load, syncdir

HERE = Path(__file__).parent
NS = "otel-demo"
TAG = "rca.local/owner"
CHAOS = "networkchaos.chaos-mesh.org"
NAME = "rca-fast-injection"
RATES = dict(
    browse=8,
    ad=3,
    recommend=3,
    order=3,
    ship=2,
    cart=2,
    image=2,
    currency=2,
    agent=1,
    chatbot=2,
    mcp=2,
)


def get(kind, name):
    raw = command("get", kind, name, "--ignore-not-found", "-o", "json")
    return json.loads(raw) if raw.strip() else None


def create(doc, dry=False):
    return json.loads(
        command(
            "create",
            "-f",
            "-",
            "-o",
            "json",
            *(["--dry-run=server"] if dry else []),
            data=json.dumps(doc).encode(),
        )
    )


def remove(kind, name, owner):
    obj = get(kind, name)
    if not obj:
        return
    if obj["metadata"].get("annotations", {}).get(TAG) != owner:
        raise RuntimeError("Чужой объект " + name)
    command("delete", kind, name, "--wait=true", "--timeout=45s", timeout=50)
    if get(kind, name):
        raise RuntimeError("Не удалён " + name)


def restore(base, uid):
    file = base / "active.json"
    if not file.exists():
        return
    state = load(file)
    if state["namespace"] != uid:
        raise RuntimeError("Сменился UID namespace, автоматический откат запрещён")
    owner = state["owner"]
    remove(CHAOS, NAME, owner)
    remove("pod", "rca-load", owner)
    if "config" in state:
        telemetry.change(state["config"], undo=True)
    remove("pod", "rca-tap", owner)
    file.unlink()
    syncdir(base)


def meta(name, owner):
    return dict(name=name, namespace=NS, annotations={TAG: owner})


def pod(name, owner, image, cmd, env, seconds):
    container = dict(
        name=name,
        image=image,
        imagePullPolicy="IfNotPresent",
        command=cmd,
        env=[dict(name=k, value=v) for k, v in env.items()],
        securityContext=dict(
            allowPrivilegeEscalation=False, capabilities=dict(drop=["ALL"])
        ),
        resources=dict(
            requests=dict(cpu="50m", memory="64Mi"), limits=dict(memory="512Mi")
        ),
    )
    doc = dict(
        apiVersion="v1",
        kind="Pod",
        metadata=meta(name, owner),
        spec=dict(
            restartPolicy="Never",
            activeDeadlineSeconds=seconds,
            terminationGracePeriodSeconds=2,
            automountServiceAccountToken=False,
            containers=[container],
        ),
    )
    create(doc)
    command(
        "wait", "pod/" + name, "--for=condition=Ready", "--timeout=120s", timeout=130
    )
    return get("pod", name)["status"]["podIP"]


def config(rec, ip, token):
    doc = yaml.safe_load(rec["new"])
    pipes = [
        v
        for k, v in doc["service"]["pipelines"].items()
        if k.split("/")[0] == "traces"
        and any(
            x.split("/")[0] in ("spanmetrics", "span_metrics") for x in v["exporters"]
        )
    ]
    if len(pipes) != 1:
        raise RuntimeError("Проверьте traces pipelines")
    exp = doc["exporters"]
    key = (
        "otlp_http" if any(k.split("/")[0] == "otlp_http" for k in exp) else "otlphttp"
    ) + "/rca"
    if key in exp:
        raise RuntimeError("Уже подключён OTLP rca")
    exp[key] = dict(
        endpoint=f"http://{ip}:4318",
        encoding="json",
        compression="gzip",
        headers={"X-RCA": token},
        timeout="5s",
    )
    pipes[0]["exporters"].append(key)
    new = yaml.safe_dump(doc, sort_keys=False, width=4096)
    if yaml.safe_load(new) != doc:
        raise RuntimeError("Ошибка проверки конфигурации")
    return dict(rec, new=new)


def chaos(owner, job, state):
    roster = app_logs.roster(state)
    name = roster[job["source"]]["pod"]
    peers = sorted(
        {x["pod"] for x in roster.values()}
        | {
            n
            for n in state
            if n.rsplit("-", 2)[0]
            in ("kafka", "astronomy-db", "valkey-cart", "load-generator")
        }
        | {"rca-load"}
    )
    peers.remove(name)

    def select(names):
        return dict(mode="all", selector=dict(namespaces=[NS], pods={NS: names}))

    spec = dict(
        **select([name]),
        target=select(peers),
        duration=str(job.get("duration", 20) + 30) + "s",
    )
    if job["cohort"] == "outage":
        spec.update(action="partition", direction="both")
    elif job["cohort"] == "delay" and job["variant"] in DELAYS:
        spec.update(action="delay", direction="to", delay=dict(latency=job["variant"]))
    else:
        raise ValueError("Недопустимый сценарий")
    return dict(
        apiVersion="chaos-mesh.org/v1alpha1",
        kind="NetworkChaos",
        metadata=meta(NAME, owner),
        spec=spec,
    )


def injected(owner):
    obj = get(CHAOS, NAME)
    if not obj or obj["metadata"]["annotations"].get(TAG) != owner:
        raise RuntimeError("Объект NetworkChaos отсутствует или сменился")
    conditions = {
        v["type"]: v["status"] for v in obj.get("status", {}).get("conditions", [])
    }
    return (
        conditions.get("AllInjected") == "True"
        and conditions.get("AllRecovered") != "True"
    )


def apply(owner, job, state):
    create(chaos(owner, job, state))
    for _ in range(32):
        if injected(owner):
            return
        time.sleep(0.35)
    raise RuntimeError("Chaos Mesh не подтвердил AllInjected")


def inspect():
    if json.loads(command("get", CHAOS, "-o", "json"))["items"]:
        raise RuntimeError("В otel-demo уже есть NetworkChaos")
    for n in ["rca-load", "rca-tap"]:
        if get("pod", n):
            raise RuntimeError("Имя занято " + n)
    pods = monitor.pods()
    roster = app_logs.roster(pods)
    if set(roster) != set(SERVICES):
        raise RuntimeError("Неполный состав приложений")
    for fault in ["outage", "delay"]:
        create(
            chaos("preflight", dict(source="cart", cohort=fault, variant="50ms"), pods),
            True,
        )
    agent = get("deployment", "agent")["spec"]["template"]["spec"]["containers"][0]
    for e in agent.get("env", []):
        if e["name"] == "USE_VCR" and str(e.get("value", "")).lower() in (
            "0",
            "false",
            "no",
        ):
            raise RuntimeError(
                "Для нагрузочного теста agent нужен локальный USE_VCR=True"
            )
    urls = {}
    for s in ("agent", "chatbot", "mcp", "frontend-proxy"):
        spec = get("service", s)["spec"]
        if spec.get("type") == "ExternalName" or not spec.get("selector"):
            raise RuntimeError("Не локальный Service " + s)
        port = spec["ports"][0]["port"]
        if s == "frontend-proxy":
            port = next(x["port"] for x in spec["ports"] if x["port"] == 8080)
        urls["store" if s == "frontend-proxy" else s] = f"http://{s}:{port}"
    image = get("deployment", "load-generator")["spec"]["template"]["spec"][
        "containers"
    ][0]["image"]
    for py in ["python", "python3"]:
        try:
            command(
                "exec",
                "deployment/load-generator",
                "--",
                py,
                "-S",
                "-c",
                "import http.server,gzip",
            )
            break
        except RuntimeError:
            continue
    else:
        raise RuntimeError("В load-generator нужен Python")
    return telemetry.discover(), urls, image, py


def setup(base, uid, settings, seconds, rates):
    rec, urls, image, py = settings
    owner = secrets.token_hex(12)
    token = secrets.token_hex(32)
    state = dict(namespace=uid, owner=owner)
    dump(base / "active.json", state)
    ip = pod(
        "rca-tap",
        owner,
        image,
        [py, "-S", "-u", "-c", (HERE / "relay.py").read_text()],
        dict(TOKEN=token),
        seconds + 600,
    )
    state["config"] = config(rec, ip, token)
    dump(base / "active.json", state)
    telemetry.change(state["config"])
    script = (HERE / "workload.js").read_text()
    pod(
        "rca-load",
        owner,
        "grafana/k6:1.3.0",
        [
            "/bin/sh",
            "-c",
            "exec k6 run --out json --quiet --summary-mode=disabled --log-output none - <<'RCA'\n"
            + script
            + "\nRCA\n",
        ],
        dict(
            URLS=json.dumps(urls),
            RATES=json.dumps(rates),
            DURATION=str(seconds + 240) + "s",
            K6_NO_USAGE_REPORT="true",
        ),
        seconds + 360,
    )
    return owner, token
