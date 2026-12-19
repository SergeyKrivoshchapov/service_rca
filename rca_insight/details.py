"""Non-modal, frozen-snapshot explanation window."""

import tkinter as tk
from tkinter import ttk
from datetime import datetime
import json
from pathlib import Path
import tempfile
from paths import STATE

BLUE = "#2459b5"
ORANGE = "#b04a1d"
INK = "#142944"
GREY = "#536a84"


def clock(t):
    return datetime.fromtimestamp(t).strftime("%H:%M:%S")


def text(p, s, size=10, color=INK, bold=False, **options):
    l = tk.Label(
        p,
        text=s,
        bg=p["bg"],
        fg=color,
        font=("DejaVu Sans", size, "bold" if bold else "normal"),
        anchor="w",
        justify="left",
        **options,
    )
    l.pack(fill="x", pady=3)
    return l


class Details:
    def __init__(self, parent, req):
        self.req = req
        w = self.w = tk.Toplevel(parent)
        w.title("RCA Insight   /   Объяснение прогноза")
        w.configure(bg="white", padx=18, pady=12)
        w.geometry(
            f"{min(940,w.winfo_screenwidth()-60)}x{min(740,w.winfo_screenheight()-80)}"
        )
        w.minsize(720, 550)
        end = req["end"]
        text(
            w,
            req["name"]
            + "    /    "
            + req["model"].split("/")[-1]
            + "    •    "
            + clock(end - 60)
            + " – "
            + clock(end),
            10,
            GREY,
            True,
        )
        self.title = text(w, "Рассчитываю вклады признаков…", 16, INK, True)
        self.info = text(
            w,
            "Это окно зафиксировано. Управление сбоем остаётся в главном окне.",
            9,
            GREY,
        )

    def show(self, r):
        if not self.w.winfo_exists():
            return
        if "error" in r:
            self.title.config(text="Расчёт недоступен")
            self.info.config(text=r["error"], wraplength=665)
            return
        a = r["analysis"]
        w = self.w
        self.title.config(
            text=f"1   {a['first']}      /      2   {a['second']}"
            + ("    •    равенство" if a["gap"] == 0 else "")
        )
        warning = a["residual"] > max(0.01, abs(a["gap"] - a["zero"]) * 0.05)
        self.info.config(
            text=f"Разрыв баллов   {a['gap']:.4g}      На нулевом входе   {a['zero']:.4g}      Погрешность IG   {a['residual']:.3g}"
            + ("   •   высокая" if warning else "")
            + ("   •   неполные данные" if self.req["partial"] else ""),
            fg=ORANGE if warning or self.req["partial"] else GREY,
        )
        line = tk.Frame(w, bg="white")
        line.pack(fill="x", pady=4)
        for s, col in [
            (f"●   в пользу {a['first']}", BLUE),
            (f"●   в пользу {a['second']}", ORANGE),
        ]:
            tk.Label(
                line, text=s, fg=col, bg="white", font=("DejaVu Sans", 10, "bold")
            ).pack(side="left", padx=4)
        ttk.Button(line, text="Сохранить JSON", command=lambda: self.save(r)).pack(
            side="right"
        )
        if a["timeline"]:
            vals = a["timeline"]
            peak = max(map(abs, vals)) or 1
            self.caption = text(
                w, "Вклад по времени   •   наведите на одно из 29 окон", 9, GREY
            )
            bar = tk.Canvas(w, height=32, bg="white", highlightthickness=0)
            bar.pack(fill="x")

            def draw(e):
                bar.delete("all")
                step = e.width / len(vals)
                for k, v in enumerate(vals):
                    c = (36, 89, 181) if v >= 0 else (176, 74, 29)
                    colour = "#%02x%02x%02x" % tuple(
                        int(240 + (i - 240) * abs(v) / peak) for i in c
                    )
                    bar.create_rectangle(
                        k * step, 1, (k + 1) * step - 2, 30, fill=colour, outline=""
                    )

            def hover(e):
                k = min(len(vals) - 1, max(0, int(e.x * len(vals) / bar.winfo_width())))
                start = self.req["end"] - 60 + 2 * k
                self.caption.config(
                    text=f"Окно {k+1}     {clock(start)} – {clock(start+4)}     вклад {vals[k]:+.4g}"
                )

            bar.bind("<Configure>", draw)
            bar.bind("<Motion>", hover)
        self.note = text(w, "", 9, GREY, wraplength=670)
        self.status = text(w, "", 9, GREY, wraplength=680)
        tabs = ttk.Notebook(w)
        tabs.pack(fill="both", expand=True, pady=6)
        self.notes = []
        for key, title, note in [
            (
                "groups",
                "Группы",
                "Суммы Integrated Gradients по группам. Положительные и отрицательные вклады могут компенсироваться.",
            ),
            (
                "features",
                "Признаки",
                "Сумма по всему окну. Выберите строку, чтобы увидеть самый сильный отдельный вклад этого признака.",
            ),
            (
                "nodes",
                "Сервисы",
                "Учитываются только признаки узлов. Прямые атрибуты рёбер показаны отдельно в группах.",
            ),
            (
                "edges",
                "Связи",
                "На сколько уменьшился бы разрыв без этой связи во всех окнах. Признаки узлов фиксированы. Значения не складываются.",
            ),
        ]:
            if key == "edges" and not a["graph"]:
                continue
            self.notes.append(note)
            frame = tk.Frame(tabs, bg="white")
            tabs.add(frame, text="  " + title + "  ")
            self.page(frame, a[key], a["loc"] if key == "features" else {})

        def select(*_):
            self.note.config(text=self.notes[tabs.index("current")])
            self.status.config(
                text="Вклады относятся к решению модели. Они не доказывают причину сбоя."
            )

        tabs.bind("<<NotebookTabChanged>>", select)
        select()

    def page(self, frame, rows, loc):
        canvas = tk.Canvas(frame, bg="white", highlightthickness=0)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
        scroll.pack(side="right", fill="y")
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(fill="both", expand=True)
        peak = max((abs(v) for _, v in rows), default=1) or 1

        def draw(e):
            canvas.delete("all")
            canvas.configure(scrollregion=(0, 0, e.width, max(36, len(rows) * 32)))
            if not rows:
                canvas.create_text(
                    12, 18, text="Нет ненулевых вкладов", anchor="w", fill=GREY
                )
            for i, (name, val) in enumerate(rows):
                y = i * 32 + 16
                col = BLUE if val > 0 else ORANGE
                if i % 2 == 0:
                    canvas.create_rectangle(
                        0, y - 16, e.width, y + 16, fill="#f4f7fb", outline=""
                    )
                short = name if len(name) <= 46 else name[:43] + "…"
                canvas.create_text(
                    10, y, text=short, fill=INK, font=("DejaVu Sans", -12), anchor="w"
                )
                x = e.width * 0.54
                canvas.create_rectangle(
                    x,
                    y - 5,
                    x + abs(val) / peak * (e.width * 0.46 - 104),
                    y + 5,
                    fill=col,
                    outline="",
                )
                canvas.create_text(
                    e.width - 10,
                    y,
                    text=f"{val:+.4g}",
                    anchor="e",
                    fill=col,
                    font=("DejaVu Sans", 10, "bold"),
                )

        def detail(e):
            i = int(canvas.canvasy(e.y) // 32)
            if 0 <= i < len(rows):
                name = rows[i][0]
                msg = name
                if name in loc:
                    s, k, val = loc[name]
                    stamp = (
                        clock(self.req["end"] - 60 + k)
                        if not self.req["model"].endswith("/events")
                        else "весь интервал"
                    )
                    msg += f"   •   {s}   •   {stamp}   •   {val:+.4g}"
                self.status.config(text=msg)

        canvas.bind("<Button-1>", detail)
        canvas.bind("<Configure>", draw)
        canvas.bind("<Button-4>", lambda e: canvas.yview_scroll(-2, "units"))
        canvas.bind("<Button-5>", lambda e: canvas.yview_scroll(2, "units"))

    def save(self, r):
        try:
            path = STATE / "explanations"
            path.mkdir(exist_ok=True, parents=True)
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=path,
                prefix=str(self.req["end"]) + "-",
                suffix=".json",
                delete=False,
            ) as f:
                json.dump(r, f, ensure_ascii=False, indent=2, allow_nan=False)
            self.status.config(text=f.name)
        except OSError as exc:
            self.status.config(text=str(exc))
