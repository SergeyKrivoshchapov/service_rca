import statistics


def aggregate(rows):
    groups = {}
    keys = ("split", "group", "method", "profile", "n")
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    result = []
    for k, items in groups.items():
        row = dict(zip(keys, k), seeds=len(items))
        for name in ("accuracy", "macro_f1", "auroc", "mean_rank", "median_ms"):
            if name in items[0]:
                values = [r[name] for r in items]
                row[name] = statistics.mean(values)
                row[name + "_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
        result.append(row)
    return result
