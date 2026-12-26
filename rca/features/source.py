from datetime import datetime

from .schema import EDGE_KEY, MSG_KEY, identity


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stamp(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    check(t.tzinfo is not None, f"Нет часового пояса {s}")
    return t.timestamp()


def validate(row, where):
    names = [n["service"] for n in row["nodes"]]
    check(
        all(names) and len(names) == len(set(names)),
        f"{where} повтор или пустое имя узла",
    )
    for section, fields, ends in (("edges", EDGE_KEY, 2), ("messaging", MSG_KEY, 1)):
        ids = [identity(e, fields) for e in row[section]]
        check(len(ids) == len(set(ids)), f"{where} повтор записи {section}")
        check(
            all(set(k[:ends]) <= set(names) for k in ids),
            f"{where} нет узла для {section}",
        )
