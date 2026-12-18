"""Sharp bounds on the expected cost of one coupling with fixed token marginals."""

from __future__ import annotations

from heapq import heappop, heappush
from math import lcm

from .coupling import _weights


def _problem(p, q, costs):
    # Normalize the binary floats exactly. Preserve even subnormal mass.
    x, y = _weights(p), _weights(q)
    sx, sy = sum(x.values()), sum(y.values())
    total = lcm(sx, sy)
    rows = {i: x[i] * (total // sx) for i in sorted(x)}
    cols = {j: y[j] * (total // sy) for j in sorted(y)}
    if not isinstance(costs, dict):
        raise ValueError("expected a dictionary of pair costs")
    for pair in costs:
        if (
            type(pair) is not tuple
            or len(pair) != 2
            or any(type(k) is not int or k < 0 for k in pair)
        ):
            raise ValueError("expected pairs of nonnegative integer token IDs")
    for i in rows:
        for j in cols:
            cost = costs.get((i, j))
            if type(cost) is not int or cost < 0:
                raise ValueError(f"expected a nonnegative integer cost for pair {(i, j)}")
    return rows, cols, total


def _shortest(start, costs, flow, need, price):
    """Find a cheapest residual path from this row to any unfilled column."""
    # Column nodes precede row nodes so equal distances prefer columns.
    n = len(need)
    dist = [None] * len(price)
    prev = [None] * len(price)
    dist[start] = 0
    queue = [(0, start)]
    while queue:
        d, node = heappop(queue)
        if d != dist[node]:
            continue
        if node < n:
            if need[node]:
                # Cap every distance at d, then shift by -d. All closer nodes
                # have settled. New reduced costs stay nonnegative everywhere.
                for v, dv in enumerate(dist):
                    if dv is not None and dv < d:
                        price[v] += dv - d
                return node, prev
            # Every positive edge is tight, so reversing it costs zero.
            for row in flow[node]:
                if dist[row] is None or d < dist[row]:
                    dist[row], prev[row] = d, node
                    heappush(queue, (d, row))
        else:
            for col, cost in enumerate(costs[node - n]):
                candidate = d + cost + price[node] - price[col]
                if dist[col] is None or candidate < dist[col]:
                    dist[col], prev[col] = candidate, node
                    heappush(queue, (candidate, col))
    raise ArithmeticError("no augmenting path")


def _solve(rows, cols, costs, maximize):
    matrix = [[costs[i, j] for j in cols] for i in rows]
    if maximize:
        ceiling = max(map(max, matrix))
        matrix = [[ceiling - c for c in row] for row in matrix]
    n = len(cols)
    flow = [{} for _ in cols]  # positive flows indexed by column, then row node
    need = list(cols.values())
    price = [0] * (len(rows) + n)
    for start, remaining in enumerate(rows.values(), n):
        while remaining:
            end, prev = _shortest(start, matrix, flow, need, price)
            amount = min(remaining, need[end])
            row = prev[end]
            while row != start:
                col = prev[row]
                amount = min(amount, flow[col][row])
                row = prev[col]

            # Reroute existing mass along the alternating path.
            col = end
            while True:
                row = prev[col]
                flow[col][row] = flow[col].get(row, 0) + amount
                if row == start:
                    break
                col = prev[row]
                flow[col][row] -= amount
                if not flow[col][row]:
                    del flow[col][row]
            need[end] -= amount
            remaining -= amount

    ids = list(rows)
    routes = sorted(
        (ids[r - n], j, w) for j, incoming in zip(cols, flow) for r, w in incoming.items()
    )
    if maximize:
        return routes, price[n:], [ceiling - v for v in price[:n]]
    return routes, [-u for u in price[n:]], price[:n]


def _endpoint(rows, cols, total, costs, maximize):
    routes, u, v = _solve(rows, cols, costs, maximize)
    numerator = sum(w * costs[i, j] for i, j, w in routes)
    certificate = dict(
        rows=[[i, value] for i, value in zip(rows, u)],
        columns=[[j, value] for j, value in zip(cols, v)],
        numerator=str(numerator),
        denominator=str(total),
        units=[str(w) for _, _, w in routes],
    )
    return numerator / total, [[i, j, w / total] for i, j, w in routes], certificate


def _potentials(pairs, marginal):
    if len(pairs) != len(marginal):
        raise ValueError("wrong number of potentials")
    values = {}
    for token, value in pairs:
        if type(token) is not int or type(value) is not int:
            raise ValueError("invalid potential")
        values[token] = value
    if values.keys() != marginal.keys():
        raise ValueError("missing potential")
    return values


def _verified(rows, cols, total, costs, bound, plan, cert, maximize):
    if type(bound) not in (float, int) or not isinstance(plan, list):
        return False
    u = _potentials(cert["rows"], rows)
    v = _potentials(cert["columns"], cols)
    sign = -1 if maximize else 1
    for i in rows:
        for j in cols:
            gap = costs[i, j] - u[i] - v[j]
            if sign * gap < 0:
                return False
    if cert["denominator"] != str(total) or not isinstance(cert["units"], list):
        return False
    if len(cert["units"]) != len(plan):
        return False
    left, right = rows.copy(), cols.copy()
    primal = 0
    seen = set()
    for (i, j, mass), units in zip(plan, cert["units"]):
        if type(i) is not int or type(j) is not int or type(mass) not in (float, int):
            return False
        if (i, j) in seen:
            return False
        seen.add((i, j))
        w = int(units)
        if w <= 0 or str(w) != units or mass != w / total or u[i] + v[j] != costs[i, j]:
            return False
        left[i] -= w
        right[j] -= w
        primal += costs[i, j] * w
    dual = sum(u[i] * rows[i] for i in rows) + sum(v[j] * cols[j] for j in cols)
    return (
        not any(left.values())
        and not any(right.values())
        and primal == dual
        and cert["numerator"] == str(primal)
        and bound == primal / total
    )


def verify_transport_bounds(p, q, costs, result) -> bool:
    """Check both endpoint certificates with exact arithmetic, without solving again."""
    rows, cols, total = _problem(p, q, costs)
    try:
        return _verified(
            rows,
            cols,
            total,
            costs,
            result["low"],
            result["minimizer"],
            result["min_certificate"],
            False,
        ) and _verified(
            rows,
            cols,
            total,
            costs,
            result["high"],
            result["maximizer"],
            result["max_certificate"],
            True,
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def transport_bounds(
    p: dict[int, float], q: dict[int, float], costs: dict[tuple[int, int], int]
) -> dict:
    """Extremize expected total cost over joint distributions with marginals p and q.

    Supply a nonnegative integer cost for each positive-support pair. For
    paired mismatch counts, compare continuations up to and including the
    earlier EOS, with one joint draw for the whole window. See docs/transport.md.

    Return low/high, sparse minimizer/maximizer triples [i, j, mass], and
    certificates with exact integer masses and dual potentials. Only display
    values round to binary64. Ties resolve deterministically by token ID.
    """
    rows, cols, total = _problem(p, q, costs)
    low, minimizer, minimum = _endpoint(rows, cols, total, costs, False)
    high, maximizer, maximum = _endpoint(rows, cols, total, costs, True)
    result = dict(
        low=low,
        high=high,
        minimizer=minimizer,
        maximizer=maximizer,
        min_certificate=minimum,
        max_certificate=maximum,
    )
    if not verify_transport_bounds(p, q, costs, result):
        raise ArithmeticError("invalid transport certificate")
    return result
