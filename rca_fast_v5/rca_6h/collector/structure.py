"""Directed simple observed graph. Outward closeness with reachable fraction."""


def centralities(names, edges):
    adj = {k: set() for k in names}
    for e in edges:
        if e["caller"] != e["callee"]:
            adj[e["caller"]].add(e["callee"])
    n = len(names)
    scores = {i: 1 / n for i in names}
    result = {
        i: dict(
            in_degree=sum(i in s for s in adj.values()),
            out_degree=len(adj[i]),
            betweenness=0.0,
            closeness=0.0,
        )
        for i in names
    }
    for _ in range(150):
        base = (0.15 + 0.85 * sum(scores[i] for i in names if not adj[i])) / n
        new = dict.fromkeys(names, base)
        for i in names:
            for j in adj[i]:
                new[j] += 0.85 * scores[i] / len(adj[i])
        delta = sum(abs(new[i] - scores[i]) for i in names)
        scores = new
        if delta < 1e-10:
            break
    for s in names:
        result[s]["pagerank"] = scores[s]
        q = [s]
        distance = {s: 0}
        paths = {s: 1}
        pred = {i: [] for i in names}
        dep = dict.fromkeys(names, 0.0)
        for i in q:
            for j in sorted(adj[i]):
                if j not in distance:
                    distance[j] = distance[i] + 1
                    paths[j] = 0
                    q.append(j)
                if distance[j] == distance[i] + 1:
                    pred[j].append(i)
                    paths[j] += paths[i]
        if len(q) > 1:
            result[s]["closeness"] = (len(q) - 1) ** 2 / ((n - 1) * sum(distance.values()))
        for i in reversed(q[1:]):
            for j in pred[i]:
                dep[j] += paths[j] / paths[i] * (1 + dep[i])
            if n > 2:
                result[i]["betweenness"] += dep[i] / ((n - 1) * (n - 2))
    return result
