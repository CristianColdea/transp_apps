from __future__ import annotations

import copy
import math

import numpy as np
import numpy.typing as npt

from dispatch import (
    DRIVE_LIMIT,
    Assignment,
    FleetState,
    Order,
    Vehicle,
    baseline_policy,
    compute_metrics,
    dispatch_policy,
    is_feasible,
)

# Fake network: 6 nodes. Every off-diagonal travel time is 600 s unless set below.
BASE, X, Y, P, Q, D = 100, 101, 102, 103, 104, 105
index = {node: i for i, node in enumerate([BASE, X, Y, P, Q, D])}
tt: npt.NDArray[np.float64] = np.full((6, 6), 600.0)
np.fill_diagonal(tt, 0.0)
# Greedy trap: X is closest to P, but Y is far from Q.
tt[index[X], index[P]] = 100.0
tt[index[Y], index[P]] = 200.0
tt[index[X], index[Q]] = 150.0
tt[index[Y], index[Q]] = 1000.0
NOW = 3600.0


def check(name: str, ok: bool) -> None:
    """Print one check result."""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def veh(
    vid: int, node: int = BASE, capacity: float = 7.0, status: str = "idle",
    drive_time: float = 0.0,
) -> Vehicle:
    """A vehicle at node."""
    return Vehicle(vid, capacity, node, status, 0.0, drive_time, 0.0)


def order(oid: int, load: int = P, tonnage: float = 2.0) -> Order:
    """A pending order from load to D."""
    return Order(oid, 0.0, load, D, tonnage)


def state_with(vehicles: list[Vehicle], orders: list[Order]) -> FleetState:
    """A FleetState in which every given order is pending."""
    return FleetState(
        vehicles={v.id: v for v in vehicles},
        orders={o.id: o for o in orders},
        pending={o.id for o in orders},
    )


def pairs(result: list[Assignment]) -> list[tuple[int, int]]:
    """(vehicle_id, order_id) pairs, in the returned order."""
    return [(a.vehicle_id, a.order_id) for a in result]


def total_to_load(state: FleetState, result: list[Assignment]) -> float:
    """Sum of travel times to the loading node over the assignments."""
    return sum(
        float(tt[index[state.vehicles[a.vehicle_id].node],
                 index[state.orders[a.order_id].load_node]])
        for a in result
    )


# --- 1. Only feasible pairs, no vehicle or order twice, state untouched -------
mixed = state_with(
    [
        veh(0, capacity=1.2),                           # too small for most
        veh(1, status="en_route"),                      # not idle
        veh(2, capacity=24.0, drive_time=DRIVE_LIMIT),  # no driving time left
        veh(3, node=X, capacity=3.5),
        veh(4, node=Y, capacity=7.0),
        veh(5, capacity=24.0),
    ],
    [order(0, tonnage=1.0), order(1, load=Q, tonnage=3.0), order(2, tonnage=6.5),
     order(3, load=Q, tonnage=20.0), order(4, tonnage=30.0), order(5, tonnage=5.0)],
)
before = copy.deepcopy(mixed)
r = baseline_policy(mixed, NOW, tt, index)
print(f"     mixed case: {pairs(r)}")
check("every returned pair passes is_feasible",
      all(is_feasible(before.vehicles[a.vehicle_id], before.orders[a.order_id],
                      tt, index) for a in r))
check("no vehicle used twice", len({a.vehicle_id for a in r}) == len(r))
check("no order used twice", len({a.order_id for a in r}) == len(r))
check("sorted by order_id, issued at now",
      [a.order_id for a in r] == sorted(a.order_id for a in r)
      and all(a.issued_at == NOW for a in r))
check("state unchanged", mixed == before)

# --- 2. Greedy trap: dispatcher strictly better ---------------------------------
trap = state_with([veh(0, node=X), veh(1, node=Y)], [order(0, load=P), order(1, load=Q)])
rb = baseline_policy(trap, NOW, tt, index)
rd = dispatch_policy(trap, NOW, tt, index)
tb, td = total_to_load(trap, rb), total_to_load(trap, rd)
print(f"     baseline {pairs(rb)} total {tb:.0f} s; dispatcher {pairs(rd)} total {td:.0f} s")
check("dispatcher total strictly smaller than baseline", td < tb)

# --- 3. Ties broken as in the dispatcher ------------------------------------------
cap_tie = state_with([veh(0, capacity=24.0), veh(1, capacity=3.5)], [order(0)])
id_tie = state_with([veh(5), veh(3)], [order(0)])
rc = baseline_policy(cap_tie, NOW, tt, index)
ri = baseline_policy(id_tie, NOW, tt, index)
check("same distance: smallest sufficient capacity (3.5 t) chosen",
      pairs(rc) == [(1, 0)] == pairs(dispatch_policy(cap_tie, NOW, tt, index)))
check("identical vehicles: lowest id chosen",
      pairs(ri) == [(3, 0)] == pairs(dispatch_policy(id_tie, NOW, tt, index)))

# --- 4. compute_metrics on a hand-built state ----------------------------------
done = FleetState(
    vehicles={0: Vehicle(0, 7.0, BASE, "idle", 0.0, 0.0, 3600.0),
              1: Vehicle(1, 7.0, BASE, "idle", 0.0, 0.0, 1800.0)},
    orders={0: Order(0, 0.0, P, D, 1.0), 1: Order(1, 600.0, P, D, 1.0),
            2: Order(2, 900.0, P, D, 1.0)},
    completed={0: 1800.0, 1: 4200.0},   # 1800 s and 3600 s in the system
    cycle_times=[2.0, 4.0, 6.0],
    end_time=7200.0,
)
m = compute_metrics(done)
expected = {
    "mean_time_in_system_min": 45.0,        # (1800 + 3600) / 2 / 60
    "unserved_orders": 1.0,
    "fleet_utilization_pct": 37.5,          # 5400 / (2 * 7200) * 100
    "mean_cycle_ms": 4.0,
    "max_cycle_ms": 6.0,
}
print(f"     metrics: {m}")
check("five keys with the expected values", m == expected)
check("every value is a plain float", all(type(v) is float for v in m.values()))

empty = FleetState(vehicles={0: Vehicle(0, 7.0, BASE, "idle", 0.0, 0.0, 0.0)},
                   orders={0: Order(0, 0.0, P, D, 1.0)})
e = compute_metrics(empty)
print(f"     empty: {e}")
check("no completed order: mean_time_in_system_min is nan",
      math.isnan(e["mean_time_in_system_min"]))
check("end_time 0: fleet_utilization_pct is nan", math.isnan(e["fleet_utilization_pct"]))
check("no ticks: mean_cycle_ms and max_cycle_ms are nan",
      math.isnan(e["mean_cycle_ms"]) and math.isnan(e["max_cycle_ms"]))
check("empty case: unserved_orders is 1.0", e["unserved_orders"] == 1.0)
