from __future__ import annotations

import logging
import math
from typing import Any

import networkx as nx
import numpy as np
import numpy.typing as npt

from dispatch import (
    DRAIN_LIMIT,
    DRIVE_LIMIT,
    TICK,
    Assignment,
    FleetState,
    Jam,
    Order,
    Policy,
    Vehicle,
    build_travel_time_matrix,
    dispatch_policy,
    generate_jams,
    generate_orders,
    make_fleet,
    run_simulation,
)

# --- Synthetic network: 2 x 3 grid near Antwerp, all streets two-way ---------
#   10 - 11 - 12        rows about 1.1 km apart, columns about 0.7 km apart
#   |    |    |
#   13 - 14 - 15
G: nx.MultiDiGraph[int] = nx.MultiDiGraph()
for node, (row, col) in {10: (0, 0), 11: (0, 1), 12: (0, 2),
                         13: (1, 0), 14: (1, 1), 15: (1, 2)}.items():
    G.add_node(node, y=51.22 - 0.01 * row, x=4.40 + 0.01 * col)
for u, v, t in [(10, 11, 300.0), (11, 12, 360.0), (13, 14, 420.0),
                (14, 15, 330.0), (10, 13, 480.0), (11, 14, 390.0), (12, 15, 450.0)]:
    G.add_edge(u, v, travel_time=t)
    G.add_edge(v, u, travel_time=t)

BASE = 10
CANDIDATES = [11, 12, 13, 14, 15]
KEY_NODES = [BASE] + CANDIDATES
tt0, index = build_travel_time_matrix(G, KEY_NODES)
CAPACITIES = [3.5, 7.0]
HORIZON = 3600.0


class Collect(logging.Handler):
    """Keep every log record emitted by the dispatch module."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


collector = Collect()
logging.getLogger("dispatch").addHandler(collector)


def check(name: str, ok: bool) -> None:
    """Print one check result."""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def records(state: FleetState, kind: str) -> list[tuple[float, dict[str, Any]]]:
    """(time, details) of every log record of one type."""
    return [(t, d) for t, k, d in state.log if k == kind]


def run(
    vehicles: list[Vehicle], orders: list[Order], jams: list[Jam], policy: Policy
) -> FleetState:
    """Run one simulation on the synthetic network with a fresh state."""
    state = FleetState(vehicles={v.id: v for v in vehicles})
    return run_simulation(
        state, orders, jams, policy, G, tt0, index, KEY_NODES, HORIZON
    )


# --- 1. Normal run with generated orders and jams ----------------------------
orders = generate_orders(CANDIDATES, tt0, index, BASE, 12, HORIZON, 0.2, CAPACITIES, 43)
jams = generate_jams(G, CANDIDATES, 2, HORIZON, 45)
calls = 0


def counting_policy(
    state: FleetState, now: float, tt: npt.NDArray[np.float64], index: dict[int, int]
) -> list[Assignment]:
    """dispatch_policy, counting how often it is called (once per tick)."""
    global calls
    calls += 1
    return dispatch_policy(state, now, tt, index)


s1 = run(make_fleet(3, BASE, CAPACITIES, 44), orders, jams, counting_policy)
last_free = records(s1, "vehicle_free")[-1][0]
print(f"     normal run: {len(orders)} orders, end_time {s1.end_time:.1f} s, "
      f"{len(s1.cycle_times)} ticks, {len(s1.log)} log records")
check("normal run completes every order", len(s1.completed) == len(orders))
check("end_time equals the time of the last vehicle_free record",
      s1.end_time == last_free)
times = [t for t, _, _ in s1.log]
check("log times never decrease", all(a <= b for a, b in zip(times, times[1:])))
check("len(cycle_times) equals the number of ticks (policy calls)",
      len(s1.cycle_times) == calls)
check("number of ticks = ticks at 0, 300, ... strictly before end_time",
      len(s1.cycle_times) == math.ceil(s1.end_time / TICK))
check("every logged time is a plain float", all(type(t) is float for t in times))

# --- 2. Two identical runs give identical logs -------------------------------
s2 = run(make_fleet(3, BASE, CAPACITIES, 44), orders, jams, dispatch_policy)
check("two identical runs give identical logs", s2.log == s1.log)

# --- 3. Break: the vehicle can serve the order only after resting ------------
trip = float(tt0[index[BASE], index[12]] + tt0[index[12], index[15]])
tired = Vehicle(0, 7.0, BASE, "idle", 0.0, DRIVE_LIMIT - trip + 1.0, 0.0)
s3 = run([tired], [Order(0, 0.0, 12, 15, 2.0)], [], dispatch_policy)
brk = records(s3, "break_started")
ended = records(s3, "break_ended")
assigned = records(s3, "assignment_issued")
check("tired vehicle starts a break at tick 0", [t for t, _ in brk] == [0.0])
check("break ends at 2700 s", [t for t, _ in ended] == [2700.0])
check("order assigned after the break, at 2700 s",
      [t for t, _ in assigned] == [2700.0])
check("order delivered", s3.completed.keys() == {0})

# --- 4. Jam: same trip, longer t_to_load ---------------------------------------
centre = (float(G.nodes[14]["y"]), float(G.nodes[14]["x"]))
jam = Jam(0, centre, 100.0, 0.5, 0.0, 5000.0)  # covers node 14 only
order = Order(0, 50.0, 14, 15, 2.0)
fresh = Vehicle(0, 7.0, BASE, "idle", 0.0, 0.0, 0.0)
s4a = run([fresh], [order], [], dispatch_policy)
fresh = Vehicle(0, 7.0, BASE, "idle", 0.0, 0.0, 0.0)
s4b = run([fresh], [order], [jam], dispatch_policy)
free_t = records(s4a, "assignment_issued")[0][1]["t_to_load"]
jam_t = records(s4b, "assignment_issued")[0][1]["t_to_load"]
print(f"     t_to_load without jam {free_t:.1f} s, during jam {jam_t:.1f} s")
check("assignment during a jam has a longer t_to_load", jam_t > free_t)

# --- 5. Do-nothing policy triggers the drain cap -------------------------------
def idle_policy(
    state: FleetState, now: float, tt: npt.NDArray[np.float64], index: dict[int, int]
) -> list[Assignment]:
    """A policy that never assigns anything."""
    return []


collector.records.clear()
s5 = run(make_fleet(3, BASE, CAPACITIES, 44), orders, [], idle_policy)
warnings = [r for r in collector.records if r.levelno == logging.WARNING]
check("do-nothing policy: all orders unserved",
      not s5.completed and len(s5.orders) == len(orders))
check(f"end_time == horizon + DRAIN_LIMIT ({HORIZON + DRAIN_LIMIT:.0f} s)",
      s5.end_time == HORIZON + DRAIN_LIMIT)
check("one drain-cap warning logged", len(warnings) == 1)
if warnings:
    print(f"     warning: {warnings[0].getMessage()}")
