import paths, live
from details import Details
import tkinter as tk
from tkinter import ttk, messagebox
import argparse, queue, threading, signal, time, math, sys
from live import SERVICES

BG = "#f1f5fa"
INK = "#142944"
MUTED = "#526881"
BLUE = "#2058c8"
WHITE = "#ffffff"
FONT = "DejaVu Sans"
NAMES = {
    "graph_transformer": "Graph Transformer",
    "gat": "GAT",
    "graphsage": "GraphSAGE",
    "mlp": "MLP",
    "lstm": "LSTM",
    "transformer": "Transformer",
    "diagfusion_otel": "DiagFusion-OTel",
    "microrank": "MicroRank",
    "random_walk": "Random Walk",
    "max_deviation": "Max-Deviation",
    "slow_calls": "Slow Calls",
}
POS = {
    "chatbot": (0.12, 0.09),
    "mcp": (0.12, 0.24),
    "agent": (0.12, 0.40),
    "frontend-proxy": (0.12, 0.59),
    "image-provider": (0.12, 0.82),
    "frontend": (0.37, 0.45),
    "ad": (0.37, 0.12),
    "checkout": (0.37, 0.74),
    "accounting": (0.37, 0.92),
    "recommendation": (0.63, 0.12),
    "product-catalog": (0.88, 0.12),
    "currency": (0.63, 0.34),
    "cart": (0.63, 0.51),
    "shipping": (0.63, 0.67),
    "quote": (0.88, 0.67),
    "payment": (0.88, 0.82),
    "email": (0.88, 0.49),
    "fraud-detection": (0.63, 0.92),
}
assert set(POS) == set(SERVICES)


def label(parent, text="", size=10, fg=INK, bold=False, **kw):
    return tk.Label(
        parent,
        text=text,
        font=(FONT, size, "bold" if bold else "normal"),
        fg=fg,
        bg=parent["bg"],
        anchor="w",
        **kw,
    )


def clock(t):
    return time.strftime("%H:%M:%S", time.localtime(t))


def first(rows):
    top = [x["service"] for x in rows if x["top_weight"]]
    if not top:
        return "нет оценки"
    return top[0] if len(top) == 1 else f"{len(top)} на первом"


def rank(rows, s):
    return next(
        (
            f"{r['rank']:g}"
            for r in rows
            if r["service"] == s and r["score"] is not None
        ),
        "—",
    )


def choices(rows):
    def score(r):
        return "нет оценки" if r["score"] is None else f"{r['score']:.4g}"

    return [f"{r['rank']:g}   {r['service']}    ·    {score(r)}" for r in rows]


class UI:
    def __init__(self, w, args):
        self.w = w
        self.args = args
        w.title("RCA Insight  /  OpenTelemetry Demo")
        w.configure(bg=BG)
        w.geometry(
            f"{min(1470,w.winfo_screenwidth()-40)}x{min(870,w.winfo_screenheight()-70)}"
        )
        w.minsize(1070, 650)
        w.option_add("*TCombobox*Listbox.font", (FONT, 10))
        ttk.Style().theme_use("clam")
        bar = tk.Frame(w, bg="#102540", padx=20, pady=12)
        bar.pack(fill="x")
        label(bar, "RCA    /    kind-otel", 14, WHITE, True).pack(side="left")
        label(bar, "otel-demo", 10, "#b4ceee").pack(side="left", padx=18)
        self.wname = label(bar, "", 10, "#b4ceee")
        self.wname.pack(side="right")
        self.state = label(
            w, "Подключение", 11, BLUE, True, wraplength=1040, justify="left"
        )
        self.state.pack(fill="x", padx=18, pady=8)
        bottom = tk.Frame(w, bg=BG)
        bottom.pack(side="bottom", fill="x", padx=16, pady=9)
        self.connect = ttk.Button(bottom, text="Подключить", command=self.start)
        self.connect.pack(side="right")
        self.stop = tk.Button(
            bottom,
            text="Снять сбой",
            bg="#b12839",
            fg=WHITE,
            relief="flat",
            padx=16,
            pady=7,
            command=self.remove,
        )
        self.stop.pack(side="right", padx=10)
        self.activeLabel = label(bottom, "", 10, INK, True)
        self.activeLabel.pack(side="left")
        body = tk.Frame(w, bg=BG)
        body.pack(fill="both", expand=True, padx=16)
        panel = tk.Frame(body, bg=WHITE, padx=12, pady=10)
        panel.pack(side="right", fill="y", padx=(10, 0))
        title = tk.Frame(panel, bg=WHITE)
        title.pack(fill="x")
        label(title, "Рейтинги", 13, INK, True).pack(side="left")
        self.mode = ttk.Combobox(
            title, values=["Extended", "RED"], state="readonly", width=11
        )
        self.mode.current(0)
        self.mode.pack(side="right")
        self.mode.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        self.when = label(panel, "Ожидание данных", 9, MUTED)
        self.when.pack(fill="x", pady=6)
        table = tk.Frame(panel, bg=WHITE)
        table.pack(fill="both", expand=True)
        for i, col in enumerate(("Метод", "Первое место  ▾", "До → сейчас")):
            label(table, col, 9, MUTED).grid(row=0, column=i, sticky="w", padx=3)
        self.buttons = {}
        self.rows = {}
        for i, (key, name) in enumerate(NAMES.items(), 1):
            table.rowconfigure(i, weight=1)
            if i <= 7:
                btn = ttk.Button(
                    table, text=name + "  ›", command=lambda k=key: self.why(k)
                )
                btn.grid(row=i, column=0, sticky="ew", padx=3)
                self.buttons[key] = btn
            else:
                label(table, name, 9, INK, True).grid(
                    row=i, column=0, sticky="w", padx=3
                )
            box = ttk.Combobox(
                table, width=26, height=18, state="disabled", font=(FONT, 9)
            )
            box.set("—")
            box.grid(row=i, column=1, padx=5)
            box.bind("<<ComboboxSelected>>", lambda e: self.w.after_idle(self.refresh))
            pos = label(table, "—", 10, MUTED, True, width=10)
            pos.grid(row=i, column=2, padx=3)
            self.rows[key] = (box, pos)
        label(
            panel,
            "Стрелка показывает место выбранного сервиса.\nНажмите на название сети › для объяснения.",
            9,
            MUTED,
            justify="left",
        ).pack(anchor="w", pady=(8, 0))
        left = tk.Frame(body, bg=WHITE, padx=10, pady=10)
        left.pack(fill="both", expand=True)
        label(left, "Граф сервисов", 13, INK, True).pack(anchor="w")
        self.graphnote = label(left, "Нажмите на сервис после подключения", 9, MUTED)
        self.graphnote.pack(fill="x")
        legend = tk.Frame(left, bg=WHITE)
        legend.pack(side="bottom", fill="x")
        for s, col in [
            ("●  Без воздействия", "#147755"),
            ("●  Задержка", "#9b6400"),
            ("●  Изоляция", "#b12839"),
        ]:
            label(legend, s, 9, col).pack(side="left", padx=5)
        self.canvas = tk.Canvas(
            left, bg=WHITE, highlightthickness=0, width=500, height=460
        )
        self.canvas.pack(expand=True, fill="both")
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.closing = False
        self.running = False
        self.start()
        self.tick()
        w.protocol("WM_DELETE_WINDOW", self.close)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: w.after(0, self.close))

    def start(self):
        if self.running:
            return
        self.active = None
        self.target = None
        self.before = {}
        self.data = {}
        self.edges = []
        self.details = None
        self.until = None
        self.toggle(False)
        self.ended = None
        self.ready = False
        self.pending = False
        self.running = True
        self.stop.config(state="disabled")
        self.connect.config(state="disabled")
        self.state.config(text="Подключение…", fg=BLUE)
        self.when.config(text="Ожидание первого окна")
        self.graphnote.config(text="Связи появятся по данным телеметрии")
        self.refresh()
        self.draw()
        self.session = live.Session(self.args.weights)
        threading.Thread(target=self.session.work, daemon=False).start()

    def draw(self):
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 30:
            return
        points = {s: (x * w, y * h) for s, (x, y) in POS.items()}
        dx = min(77, w * 0.113)
        dy = min(19, h * 0.043)
        pairs = {}
        for a, b, k in self.edges:
            pairs[a, b] = k
        for (a, b), kind in pairs.items():
            x, y = points[a]
            u, v = points[b]
            # Route long links around intermediate nodes.
            mx, my = (x + u) / 2, (y + v) / 2
            if abs(u - x) < 1 and abs(v - y) > h * 0.32:
                mx += w * 0.20 * (-1 if x > w * 0.5 else 1)
            if abs(u - x) > w * 0.38:
                my -= h * 0.10

            def border(x, y):
                a, b = mx - x, my - y
                t = 1 / max(abs(a) / dx, abs(b) / dy, 0.001)
                return x + a * t, y + b * t

            c.create_line(
                *border(x, y),
                mx,
                my,
                *border(u, v),
                smooth=True,
                width=1.6,
                arrow="last",
                arrowshape=(8, 9, 4),
                fill=BLUE if self.target in (a, b) else "#96abc2",
                dash=(5, 3) if kind == "async" else (),
            )
        for s, (x, y) in points.items():
            fill, ink = "#dcf7ec", "#106048"
            if self.active and self.active[0] == s:
                fill, ink = (
                    ("#ffe2e6", "#a31d30")
                    if self.active[1] == "partition"
                    else ("#ffecb3", "#835000")
                )
            tag = "node_" + s
            c.create_rectangle(
                x - dx,
                y - dy,
                x + dx,
                y + dy,
                fill=fill,
                outline=BLUE if self.target == s else ink,
                width=2 if self.target == s else 1,
                tags=tag,
            )
            c.create_text(
                x,
                y,
                text=s,
                font=(FONT, -min(13, max(9, int(dx * 0.19))), "bold"),
                fill=ink,
                tags=tag,
            )
            c.tag_bind(tag, "<Button-1>", lambda e, name=s: self.menu(e, name))
            c.tag_bind(tag, "<Enter>", lambda e: c.config(cursor="hand2"))
            c.tag_bind(tag, "<Leave>", lambda e: c.config(cursor=""))

    def menu(self, e, s):
        if not self.ready or self.pending or self.closing:
            return
        if not self.active and self.until and time.time() - self.until > 90:
            messagebox.showwarning(
                "Телеметрия", "Последнее окно старше 90 с. Дождитесь обновления."
            )
            return
        m = tk.Menu(self.w, tearoff=False, font=(FONT, 11))
        m.add_command(label=s, state="disabled")
        m.add_separator()
        if self.active:
            m.add_command(label="Снять текущий сбой", command=self.remove)
        else:
            for v in ("50ms", "150ms", "300ms", "partition"):
                title = (
                    "Сетевая изоляция"
                    if v == "partition"
                    else "Задержка " + v[:-2] + " мс"
                )
                m.add_command(label=title, command=lambda v=v: self.request(s, v))
        try:
            m.tk_popup(e.x_root, e.y_root)
        finally:
            m.grab_release()

    def request(self, s, v):
        if self.active or self.pending or not self.ready:
            return
        self.pending = True
        self.before = self.data
        self.target = s
        self.ended = None
        self.session.commands.put((s, v))
        self.draw()
        self.refresh()

    def remove(self):
        if not self.active or self.pending:
            return
        self.pending = True
        self.stop.config(state="disabled")
        self.session.commands.put(("stop",))

    def refresh(self):
        for name, (box, pos) in self.rows.items():
            key = name + (
                "/" + self.mode.get().lower()
                if name in list(NAMES)[:6]
                else "/events" if name == "diagfusion_otel" else ""
            )
            now = self.data.get(key, [])
            box.configure(values=choices(now), state="readonly" if now else "disabled")
            box.set(first(now) if now else "—")
            value = rank(now, self.target)
            pos.config(
                text=(
                    (rank(self.before.get(key, []), self.target) + " → " + value)
                    if self.target
                    else "—"
                ),
                fg="#087750" if value == "1" else MUTED,
            )

    def toggle(self, on):
        for btn in self.buttons.values():
            btn.configure(state="normal" if on else "disabled")

    def why(self, key):
        if self.details or not self.until or not self.running:
            return
        profile = "events" if key == "diagfusion_otel" else self.mode.get().lower()
        code = key + "/" + profile
        if code not in self.data:
            messagebox.showwarning(
                "Модель", "Профиль не найден среди загруженных весов."
            )
            return
        req = dict(
            model=code,
            name=NAMES[key],
            end=self.until,
            partial=self.partial,
            weights=self.wname.cget("text"),
        )
        self.details = Details(self.w, req)
        self.toggle(False)
        self.session.commands.put(("explain", req))

    def close(self):
        if not self.running:
            self.w.destroy()
            return
        self.closing = True
        self.ready = False
        self.session.quit.set()
        self.state.config(text="Завершение сеанса и откат изменений…")

    def tick(self):
        popup = self.w.tk.call("grab", "current", self.w._w)
        if popup and "popdown" in str(popup):
            self.w.after(250, self.tick)
            return
        while True:
            try:
                kind, *args = self.session.out.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self.state.config(text=args[0], fg=BLUE)
            elif kind == "weights":
                self.wname.config(text=args[0])
            elif kind == "warm":
                self.when.config(
                    text=f"Подготовка первого окна • ещё {args[0]} с данных"
                )
            elif kind == "ready":
                self.ready = True
            elif kind == "computing" and not self.data:
                self.when.config(text="Расчёт первого рейтинга…")
            elif kind == "on":
                self.active = args
                self.pending = False
                self.stop.config(state="normal")
                self.draw()
            elif kind == "off":
                if self.active:
                    self.ended = time.time()
                self.active = None
                self.pending = False
                self.stop.config(state="disabled")
                self.draw()
            elif kind == "analysis":
                detail = self.details
                self.details = None
                self.toggle(True)
                if detail:
                    detail.show(args[0])
            elif kind == "result":
                r = args[0]
                self.partial = bool(r["issues"] or r["gaps"])
                if not self.details:
                    self.toggle(True)
                self.data = r["results"]
                self.edges = r["edges"]
                self.until = r["end"]
                self.refresh()
                self.draw()
                self.graphnote.config(
                    text="Норма и текущее окно  •  пунктир — async  •  нажмите на сервис"
                )
                self.when.config(
                    text=f"Окно {clock(self.until-60)} – {clock(self.until)}"
                )
                if r["issues"] or r["gaps"]:
                    self.when.config(
                        text="Неполное окно • "
                        + clock(self.until)
                        + "  "
                        + str(r["issues"])[:36]
                    )
            elif kind == "warn":
                self.when.config(text="Нет обновления • " + args[0][:44])
            elif kind == "error":
                self.state.config(text=args[0][:240], fg="#b12839")
                if self.closing:
                    messagebox.showerror("Проверьте откат", args[0])
            elif kind == "done":
                if self.details:
                    self.details.show(dict(error="Сеанс завершён"))
                self.details = None
                self.toggle(False)
                self.running = False
                self.ready = False
                self.connect.config(state="normal")
                self.stop.config(state="disabled")
                if self.closing:
                    self.w.destroy()
                    return
        if not self.running:
            msg = "Сеанс завершён • рейтинги остановлены"
        elif self.active:
            s, v, t = self.active
            observed = max(0, min(60, int((self.until or 0) - t)))
            msg = f"{s}   /   {v}   •   {int(time.time()-t)} с   •   в окне {observed} из 60 с"
        elif self.target:
            msg = f"{self.target}   •   " + (
                "сбой снят" if self.ended else "запрос отправлен"
            )
        else:
            msg = "Без воздействия"
        self.activeLabel.config(text=msg)
        self.w.after(250, self.tick)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights")
    p.add_argument("--restore", action="store_true")
    args = p.parse_args()
    if args.restore:
        live.restore()
    else:
        w = tk.Tk()
        UI(w, args)
        w.mainloop()
