import random, csv, io
from capture import save, load

SERVICES = tuple(
    "frontend frontend-proxy cart checkout payment shipping currency quote product-catalog recommendation ad email image-provider accounting fraud-detection agent chatbot mcp".split()
)
FAULTS = ("outage", "delay")
DELAYS = ("50ms", "150ms", "300ms")
COUNTS = {"train": 6, "validation": 3, "test": 3}
PARTS = tuple(COUNTS)
STEPS = 9


def schedule(part, seed=741):
    rng = random.Random(seed + PARTS.index(part))
    result = []
    names = list(SERVICES)
    random.Random(seed).shuffle(names)
    for rep in range(COUNTS[part]):
        for half in range(2):
            batch = []
            for i, s in enumerate(names):
                f = FAULTS[(i + half + rep) % 2]
                delay = DELAYS[(i + rep + PARTS.index(part)) % 3]
                batch.append(
                    dict(
                        source=s,
                        scenario=s + "." + f,
                        cohort=f,
                        variant="partition" if f == "outage" else delay,
                        repeat=rep + 1,
                        block=2 * rep + half + 1,
                        duration=60,
                        recovery=30,
                    )
                )
            rng.shuffle(batch)
            for j in batch:
                j["block"] = len(result) // 6 + 1
                result.append(j)
    return result


def coverage(base):
    rows = []
    for part in PARTS:
        path = base / part
        if not (path / "plan.json").exists():
            continue
        for i, j in enumerate(load(path / "plan.json")["jobs"], 1):
            folder = path / f"{i:04d}"
            result = {}
            trial = ""
            if (folder / "done.json").exists():
                trial = load(folder / "done.json")["trial"]
                result = load(folder / trial / "audit.json")
            rows.append(
                dict(
                    split=part,
                    id=i,
                    source=j["source"],
                    fault=j["cohort"],
                    variant=j["variant"],
                    repeat=j["repeat"],
                    status=result.get("status", "pending"),
                    signal=result.get("signal"),
                    probe_signal=result.get("probe_signal"),
                    windows=result.get("windows", {}).get("incident", 0),
                    baseline_calls=result.get("baseline_calls"),
                    incident_calls=result.get("incident_calls"),
                    resources=result.get("resources"),
                    recovery_calls=result.get("details", {})
                    .get("recovery", {})
                    .get("calls"),
                    unique_cpu=result.get("unique_cpu"),
                    k6_iterations=sum(
                        x["iterations"] for x in result.get("k6", {}).values()
                    ),
                    k6_dropped=sum(x["dropped"] for x in result.get("k6", {}).values()),
                    notes=" | ".join(result.get("notes", [])),
                    trial=trial,
                )
            )
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
    save(base / "coverage.csv", buf.getvalue().encode())
    ok = [r for r in rows if r["trial"]]
    print(
        f"Принято {len(ok)}/{len(rows)}, review {sum(r['status'] == 'review' for r in ok)}",
        flush=True,
    )
