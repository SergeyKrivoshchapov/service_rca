"""Campaign definitions for the user's OpenTelemetry Demo."""
import copy
import random

# Service that is changed, primary variant, experimental cohort.
CASES = {
    "adFailure": ("ad","on","single"),
    "adHighCpu": ("ad","on","resource"),
    "adManualGc": ("ad","on","resource"),
    "aiRunawayAgent": ("agent","on","agent"),
    "aiSlowResponse": ("agent","5sec","agent"),
    "cartFailure": ("cart","50%","single"),
    "emailMemoryLeak": ("email","100x","resource"),
    "failedReadinessProbe": ("cart","on","availability"),
    "imageSlowLoad": (None,"5sec","proxy"),
    "intlShippingSlowdown": ("shipping","5sec","conditional"),
    "kafkaQueueProblems": (None,"on","multi"),
    "loadGeneratorFloodHomepage": ("load-generator","on","load"),
    "paymentFailure": ("payment","50%","single"),
    "paymentUnreachable": ("checkout","on","availability"),
    "productCatalogFailure": ("product-catalog","on","conditional"),
    "productCatalogLockContention": ("product-catalog","on","single"),
    "recommendationCacheFailure": ("recommendation","on","resource"),
}
EXTRA = {"imageSlowLoad":["frontend","frontend-proxy"],
         "kafkaQueueProblems":["checkout","fraud-detection"]}
VARIANTS = {
    "emailMemoryLeak": "1x 10x 100x 1000x 10000x",
    "cartFailure": "10% 25% 50% 75% 90% 100%",
    "paymentFailure": "10% 25% 50% 75% 90% 100%",
    "aiSlowResponse":"5sec 10sec", "intlShippingSlowdown":"5sec 10sec",
    "imageSlowLoad":"5sec 10sec",
}
PRODUCT = "OLJCESPC7Z"
TARGET = "productCatalogFailure"


def plan(selection="all", variants="primary", repeats=1, seed=42):
    if repeats<1:
        raise ValueError("repeats должен быть положительным")
    names = list(CASES) if selection=="all" else selection.split(",")
    jobs = []
    rng = random.Random(seed)
    for rep in range(1,repeats+1):
        block = []
        for name in names:
            key, _, override = name.partition("=")
            if key not in CASES:
                raise ValueError(f"Флаг вне списка экспериментов: {key}")
            source, default, kind = CASES[key]
            allowed = VARIANTS.get(key,"on").split()
            opts = [override] if override else allowed if variants=="all" else [default]
            for v in opts:
                if v not in allowed:
                    raise ValueError(f"Неизвестный вариант {key}={v}")
                block.append(dict(scenario=key,variant=v,source=source,cohort=kind,
                                  components=EXTRA.get(key,[source]),repeat=rep))
        rng.shuffle(block)
        jobs.extend(block)
    return jobs


def require_neutral(cfg):
    for k,f in cfg["flags"].items():
        if f.get("defaultVariant")!="off" and (k in CASES or k=="emitRawPii" or "off" in f.get("variants",{})):
            raise ValueError(f"Сначала отключите флаг {k} в UI")
        if f.get("targeting") and k in CASES.keys() | {"emitRawPii"}:
            if k!=TARGET:
                raise ValueError(f"Непроверенные правила таргетинга: {k}")
            rule = f["targeting"].get("if",[])
            if len(rule)!=3 or rule[1:]!=["off","off"]:
                raise ValueError(f"Верните штатный targeting {TARGET} (off/off)")


def activate(cfg, job):
    require_neutral(cfg)
    copy_cfg = copy.deepcopy(cfg)
    key,v = job["scenario"],job["variant"]
    if key not in CASES or v not in VARIANTS.get(key,"on").split():
        raise ValueError("Неизвестный сценарий или вариант")
    f = copy_cfg["flags"].get(key,{})
    if f.get("state")!="ENABLED" or not {v,"off"}<=set(f.get("variants",{})):
        raise ValueError(f"В текущей версии Demo нет активного флага {key} с вариантом {v}")
    if key==TARGET:
        # The shipped targeting rule overrides defaultVariant for both branches.
        f["targeting"]={"if":[{"==":[{"var":"product_id"},PRODUCT]},v,"off"]}
    else:
        f["defaultVariant"]=v
    return copy_cfg
