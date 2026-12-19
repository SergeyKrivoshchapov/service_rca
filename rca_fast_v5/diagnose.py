"""Read-only analysis of a v2/v3/v4 session. Uses packet metadata only."""
import argparse
import json
import sqlite3
from pathlib import Path
from contextlib import closing


def report(folder):
    path = (folder/"data.sqlite").resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        end = db.execute("select max(written) from packets").fetchone()[0]
        if end is None:
            print("Нет пакетов")
            return
        print("Сессия",folder.name,"   отсчёт до последней записи SQLite")
        print("Поток        до конца, c    возраст данных, с")
        for kind,w,t in db.execute("select kind,max(written),max(hi) from packets group by kind"):
            print(f"{kind:12} {end-w:11.2f} {end-t:19.2f}")
        print("OTLP за последние 90 с. Интервал до конца | пакеты | спаны | возраст свежайшего спана на границе интервала, с")
        for stop in range(80,-1,-10):
            a=end-stop
            count,n=db.execute("select count(*),sum(n) from packets where kind='spans' and written>? and written<=?",(a-10,a)).fetchone()
            fresh=db.execute("select max(hi) from packets where kind='spans' and written<=?",(a,)).fetchone()[0]
            print(f"{stop+10:2}–{stop:2} с {count:8} {n or 0:9}",round(a-fresh,2) if fresh else "—")
        row=db.execute("select max(written),max(hi) from packets where kind='spans'").fetchone()
        if row[0] is None:print("Нет записей OTLP")
        elif end-row[0]>10:
            print("К концу сессии SQLite перестала получать пакеты спанов. Проверить приёмник и экспорт.")
        elif end-row[1]>15:
            print("Пакеты продолжали записываться с устаревшими метками времени. Возможна очередь до записи.")
        else:print("Длительного отставания спанов на последней записи не видно.")
    health=folder/"otlp-health.jsonl"
    if health.exists():
        from collections import deque
        with health.open() as f:
            for line in deque(f,5):print(line.strip())
    else:print("В этой версии нет измерений очереди и транспорта. Разделить причины задним числом нельзя.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("session",nargs="?",type=Path)
    folder=p.parse_args().session
    if not folder:
        paths=sorted(Path("campaigns_rca/stable_v5/sessions").glob("*/data.sqlite"))
        if not paths:raise SystemExit("Нет data.sqlite в campaigns_rca/stable_v5/sessions")
        folder=paths[-1].parent
    report(folder)
