from __future__ import annotations

import copy

import numpy as np
import numpy.typing as npt

from dispatch import Assignment, FleetState, Order, Vehicle, dispatch_policy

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
unchanged: list[bool] = []  # one entry per policy call


def veh(
    vid: int, node: int = BASE, capacity: float = 7.0, status: str = "idle"
) -> Vehicle:
    """A rested vehicle at node."""
    return Vehicle(vid, capacity, node, status, 0.0, 0.0, 0.0)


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


def run(state: FleetState) -> list[Assignment]:
    """Call the policy and verify that it left the state untouched."""
    before = copy.deepcopy(state)
    result = dispatch_policy(state, NOW, tt, index)
    unchanged.append(state == before)
    return result


def pairs(result: list[Assignment]) -> list[tuple[int, int]]:
    """(vehicle_id, order_id) pairs, in the returned order."""
    return [(a.vehicle_id, a.order_id) for a in result]


def check(name: str, ok: bool, result: list[Assignment]) -> None:
    """Print one check result with the assignments that were returned."""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {pairs(result)}")


def well_formed(result: list[Assignment]) -> bool:
    """Sorted by order_id, issued at NOW, no vehicle or order used twice."""
    vids = [a.vehicle_id for a in result]
    oids = [a.order_id for a in result]
    return (
        oids == sorted(oids)
        and len(set(vids)) == len(vids)
        and len(set(oids)) == len(oids)
        and all(a.issued_at == NOW for a in result)
    )


# No idle vehicles; no pending orders.
r = run(state_with([veh(0, status="en_route"), veh(1, status="on_break")], [order(0)]))
check("no idle vehicles returns []", r == [], r)
r = run(state_with([veh(0), veh(1)], []))
check("no pending orders returns []", r == [], r)

# Smallest sufficient vehicle: 24 t has the lower id, 3.5 t must still win.
r = run(state_with([veh(0, capacity=24.0), veh(1, capacity=3.5)], [order(0)]))
check("3.5 t vehicle chosen over 24 t for a 2 t order", pairs(r) == [(1, 0)], r)

# Identical vehicles: lower id wins (inserted in reverse to rule out dict order).
r = run(state_with([veh(5), veh(3)], [order(0)]))
check("identical vehicles: lower id chosen", pairs(r) == [(3, 0)], r)

# Greedy trap. Greedy in order-id order: order 0 takes vehicle 0 (100 s),
# order 1 gets vehicle 1 (1000 s), total 1100 s. Optimum: 200 + 150 = 350 s.
r = run(state_with([veh(0, node=X), veh(1, node=Y)], [order(0, load=P), order(1, load=Q)]))
total = sum(
    tt[index[X if a.vehicle_id == 0 else Y], index[P if a.order_id == 0 else Q]]
    for a in r
)
print(f"     total time to loading: {total:.0f} s (greedy 1100 s, optimum 350 s)")
check("optimum found where greedy fails",
      pairs(r) == [(1, 0), (0, 1)] and total == 350.0, r)

# More orders than vehicles.
r = run(state_with([veh(0), veh(1)], [order(0), order(1), order(2)]))
check("3 orders, 2 vehicles: 2 assignments", len(r) == 2 and well_formed(r), r)

# More vehicles than orders.
r = run(state_with([veh(0), veh(1), veh(2)], [order(0)]))
check("1 order, 3 vehicles: 1 assignment", len(r) == 1 and well_formed(r), r)

# An order nobody can serve (30 t) does not block the others.
r = run(
    state_with(
        [veh(0, capacity=7.0), veh(1, capacity=24.0)],
        [order(0, tonnage=30.0), order(1, tonnage=5.0), order(2, tonnage=20.0)],
    )
)
check("30 t order unassigned, others served",
      pairs(r) == [(0, 1), (1, 2)] and well_formed(r), r)

ok = len(unchanged) > 0 and all(unchanged)
print(f"[{'PASS' if ok else 'FAIL'}] state unchanged after all {len(unchanged)} calls")
