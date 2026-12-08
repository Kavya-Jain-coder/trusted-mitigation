"""Choose a chain of physical qubits on a heavy-hex device from its current calibration.

Score of a chain = sum of -log(1 - e) over its CZ couplers and its qubits' readout errors.
Search: randomized depth-first growth with a step budget, many restarts, keep the best window.
"""

from __future__ import annotations

import math
import random


def device_graph(target, bad: float = 0.5):
    """Undirected coupler graph with CZ error and per-qubit readout error from a Qiskit Target."""
    gate = next(g for g in ("cz", "ecr", "cx") if g in target.operation_names)
    cz = {}
    for qargs, props in target[gate].items():
        if props is None or props.error is None:
            continue
        a, b = sorted(qargs)
        cz[(a, b)] = min(cz.get((a, b), 1.0), props.error)
    ro = {}
    for (q,), props in target["measure"].items():
        ro[q] = props.error if props is not None and props.error is not None else 1.0
    cz = {e: v for e, v in cz.items() if v < bad and ro.get(e[0], 1) < bad and ro.get(e[1], 1) < bad}
    adj = {}
    for a, b in cz:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj, cz, ro


def chain_cost(path, cz, ro) -> float:
    c = sum(-math.log(1 - ro[q]) for q in path)
    c += sum(-math.log(1 - cz[tuple(sorted(e))]) for e in zip(path, path[1:]))
    return c


def best_chain(adj, cz, ro, length: int, restarts: int = 3000, seed: int = 0):
    rng = random.Random(seed)
    nodes = sorted(adj)
    best, best_cost = None, math.inf
    for _ in range(restarts):
        path = [rng.choice(nodes)]
        seen = {path[0]}
        budget = 4000
        stack = [iter(sorted(adj[path[0]], key=lambda _: rng.random()))]
        while stack and budget:
            budget -= 1
            if len(path) >= length:
                break
            nxt = next((v for v in stack[-1] if v not in seen), None)
            if nxt is None:
                stack.pop()
                seen.discard(path.pop())
                continue
            path.append(nxt)
            seen.add(nxt)
            # prefer low-error couplers, with noise so restarts explore
            stack.append(iter(sorted((v for v in adj[nxt] if v not in seen),
                                     key=lambda v: cz[tuple(sorted((nxt, v)))] * rng.uniform(0.5, 1.5))))
        if len(path) >= length:
            c = chain_cost(path, cz, ro)
            if c < best_cost:
                best, best_cost = list(path), c
    return best, best_cost
