from __future__ import annotations

import math
import time

import networkx as nx
import numpy as np
import osmnx as ox

from dispatch import (
    Jam,
    build_network,
    build_travel_time_matrix,
    jammed_graph,
    sample_candidates,
)


def check(name: str, ok: bool) -> None:
    """Print one check result."""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def covered_nodes(G: nx.MultiDiGraph[int], jam: Jam) -> set[int]:
    """Nodes within jam.radius_m of jam.centroid, computed node by node."""
    lat, lon = jam.centroid
    return {
        node
        for node, data in G.nodes(data=True)
        if ox.distance.great_circle(float(data["y"]), float(data["x"]), lat, lon)
        <= jam.radius_m
    }


G = build_network("Antwerp, Belgium", "data/antwerp_drive.graphml")
base_node = int(ox.distance.nearest_nodes(G, X=4.3580, Y=51.2600))
candidates = sample_candidates(G, 20, base_node, 42)
key_nodes = [base_node] + candidates

# Snapshot of G's travel times, to prove G is never modified.
tt_before = {(u, v, k): d["travel_time"] for u, v, k, d in G.edges(keys=True, data=True)}

# 1. Shape, diagonal, off-diagonal entries; build time.
t0 = time.perf_counter()
tt0, index = build_travel_time_matrix(G, key_nodes)
build_s = time.perf_counter() - t0
off_diag = tt0[~np.eye(len(key_nodes), dtype=bool)]
check(f"shape is {tt0.shape}, expected (21, 21)", tt0.shape == (21, 21))
check("diagonal is zero", bool(np.all(np.diag(tt0) == 0.0)))
check("off-diagonal entries finite and positive",
      bool(np.all(np.isfinite(off_diag)) and np.all(off_diag > 0.0)))
check("index follows key_nodes", all(index[n] == i for i, n in enumerate(key_nodes)))

# 2. One sample pair against a direct Dijkstra query.
a, b = candidates[0], candidates[1]
direct = nx.dijkstra_path_length(G, a, b, weight="travel_time")
print(f"     tt[a, b] = {tt0[index[a], index[b]]!r}, Dijkstra = {direct!r}")
check("sample pair matches Dijkstra",
      math.isclose(tt0[index[a], index[b]], direct, rel_tol=1e-12))

# 3. One jam, factor 0.5, centred on a candidate.
c = candidates[2]
centre = (float(G.nodes[c]["y"]), float(G.nodes[c]["x"]))
jam_a = Jam(0, centre, 1500.0, 0.5, 0.0, 3600.0)
H1 = jammed_graph(G, {0: jam_a})
cov_a = covered_nodes(G, jam_a)
n_affected = 0
doubled = unchanged = True
for u, v, k, d in H1.edges(keys=True, data=True):
    original = tt_before[(u, v, k)]
    if u in cov_a or v in cov_a:
        n_affected += 1
        doubled &= d["travel_time"] == 2.0 * original
    else:
        unchanged &= d["travel_time"] == original
print(f"     jam A: {len(cov_a)} nodes, {n_affected} edges affected")
check("affected edges exactly doubled in the copy", n_affected > 0 and doubled)
check("unaffected edges unchanged in the copy", unchanged)
tt1, _ = build_travel_time_matrix(H1, key_nodes)
check("no matrix entry decreases", bool(np.all(tt1 >= tt0)))
print(f"     entries increased: {int(np.sum(tt1 > tt0))} of {tt0.size}")

# 4. Two overlapping jams, factors 0.5 and 0.3; centre of B about 800 m from A.
offset = min(
    G.nodes,
    key=lambda n: abs(
        ox.distance.great_circle(
            float(G.nodes[n]["y"]), float(G.nodes[n]["x"]), centre[0], centre[1]
        )
        - 800.0
    ),
)
jam_b = Jam(1, (float(G.nodes[offset]["y"]), float(G.nodes[offset]["x"])),
            1000.0, 0.3, 0.0, 3600.0)
H2 = jammed_graph(G, {0: jam_a, 1: jam_b})
cov_b = covered_nodes(G, jam_b)
n_shared = 0
correct = True
for u, v, k, d in H2.edges(keys=True, data=True):
    original = tt_before[(u, v, k)]
    in_a = u in cov_a or v in cov_a
    in_b = u in cov_b or v in cov_b
    n_shared += in_a and in_b
    if in_b:
        expected = original / 0.3
    elif in_a:
        expected = original / 0.5
    else:
        expected = original
    correct &= d["travel_time"] == expected
print(f"     jam B: {len(cov_b)} nodes; edges covered by both jams: {n_shared}")
check("shared edges use 0.3, all other edges correct", n_shared > 0 and correct)

# 5. No jams: unchanged copy, same matrix.
H0 = jammed_graph(G, {})
tt_none, _ = build_travel_time_matrix(H0, key_nodes)
check("empty active_jams returns a copy, not G", H0 is not G)
check("matrix without jams equals the original", bool(np.array_equal(tt_none, tt0)))

# G must be untouched by every call above.
tt_after = {(u, v, k): d["travel_time"] for u, v, k, d in G.edges(keys=True, data=True)}
check("G unchanged after all jammed_graph calls", tt_after == tt_before)

print(f"matrix build time: {build_s:.3f} s for {len(key_nodes)} key nodes")
