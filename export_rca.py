import argparse
import csv
from pathlib import Path
import re
import tempfile


NAMES = dict(
    flow_v1="v1",
    flow_v3="v2",
    diagfusion_otel="DiagFusion*",
    gat="GAT",
    graphsage="GraphSAGE",
    graph_transformer="Graph Transformer",
    mlp="MLP",
    lstm="LSTM",
    transformer="Transformer",
    max_deviation="Max-Deviation",
)
GROUPS = ["full", "fixed", "variable", "fixed_hidden", "variable_hidden"]
HEAD = ["Метод", "Вход", "Accuracy", "Macro-F1", "AUROC", "Место", "мс"]


def read_report(path):
    groups = {}
    rows = None
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("Метод") or not line.strip("=- "):
            continue
        if line.startswith("TEST"):
            s = re.search(r"\b(FULL|FIXED|VARIABLE)\b", line)
            n = re.search(r"n\s*=\s*(\d+)", line)
            hidden = "источник скрыт" in line.lower()
            if not s or not n or int(n[1]) != (18 if hidden else 96):
                raise ValueError(line)
            key = s[1].lower() + ("_hidden" if hidden else "")
            if key not in GROUPS or key in groups:
                raise ValueError(line)
            rows = groups[key] = {}
            continue
        if rows is None:
            continue
        parts = line.rsplit(None, 6)
        name = {v: k for k, v in NAMES.items()}.get(parts[0], parts[0])
        if len(parts) != 7 or name not in NAMES or name in rows:
            raise ValueError(f"Строка {i} — {line}")
        if not re.fullmatch(r"\d+\.\d+%", parts[2]) or not all(
            re.fullmatch(r"\d+\.\d+", x) for x in parts[3:]
        ):
            raise ValueError(f"Строка {i} — {line}")
        rows[name] = [NAMES[name], *parts[1:]]
    for key in GROUPS:
        missing = NAMES.keys() - groups.get(key, {}).keys()
        if missing:
            raise ValueError(f"{key} — отсутствуют {sorted(missing)}")
    return groups


def export(path):
    groups = read_report(path)
    out = Path(tempfile.mkdtemp(prefix="article-csv-", dir=path.parent))

    def order(key):
        rows = groups[key]
        return sorted(rows, key=lambda m: -float(rows[m][2][:-1]))

    def save(name, header, data):
        with (out / (name + ".csv")).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(header)
            writer.writerows([[x.replace(".", ",") for x in row] for row in data])

    labels = [
        "Метод",
        "FULL",
        "FIXED",
        "VARIABLE",
        "FIXED (источник скрыт)",
        "VARIABLE (источник скрыт)",
    ]
    save(
        "01_accuracy",
        labels,
        [[NAMES[m]] + [groups[k][m][2] for k in GROUPS] for m in order("variable")],
    )
    save(
        "02_variable_metrics",
        HEAD[:1] + HEAD[2:],
        [[NAMES[m]] + groups["variable"][m][2:] for m in order("variable")],
    )
    save(
        "03_hidden_accuracy",
        labels[:1] + labels[-2:],
        [
            [NAMES[m]] + [groups[k][m][2] for k in GROUPS[-2:]]
            for m in order("variable_hidden")
        ],
    )
    for i, key in enumerate(
        ["variable_hidden", "fixed_hidden", "full", "fixed", "variable"], 4
    ):
        save(f"{i:02d}_{key}", HEAD, [groups[key][m] for m in order(key)])
    print(out.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report",
        type=Path,
        nargs="?",
        default=Path("results/paper-five-syc317n6/report.txt"),
    )
    export(parser.parse_args().report)
