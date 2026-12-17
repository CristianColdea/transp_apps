from __future__ import annotations

import numpy as np

from dispatch import (
    DRIVE_LIMIT,
    Order,
    Vehicle,
    fails_only_on_drive_time,
    is_feasible,
)

# Fake network: 4 nodes, travel times in seconds (no OSMnx needed).
BASE, LOAD, DEST, OTHER = 100, 101, 102, 103
index = {BASE: 0, LOAD: 1, DEST: 2, OTHER: 3}
tt = np.array(
    [
        [0.0, 1000.0, 2500.0, 1500.0],
        [1100.0, 0.0, 2000.0, 900.0],
        [2600.0, 2100.0, 0.0, 1200.0],
        [1400.0, 800.0, 1300.0, 0.0],
    ],
    dtype=np.float64,
)

ORDER = Order(id=0, arrival=0.0, load_node=LOAD, dest_node=DEST, tonnage=5.0)
TRIP = tt[index[BASE], index[LOAD]] + tt[index[LOAD], index[DEST]]  # 3000 s


def vehicle(
    status: str = "idle", capacity: float = 7.0, drive_time: float = 0.0
) -> Vehicle:
    """A vehicle at the base; by default it can serve ORDER."""
    return Vehicle(
        id=0,
        capacity=capacity,
        node=BASE,
        status=status,
        free_at=0.0,
        drive_time=drive_time,
        busy_time=0.0,
    )


def check(name: str, v: Vehicle, feasible: bool, only_drive: bool) -> None:
    """Compare both functions with the expected results and print the outcome."""
    got_f = is_feasible(v, ORDER, tt, index)
    got_d = fails_only_on_drive_time(v, ORDER, tt, index)
    ok = got_f == feasible and got_d == only_drive
    print(
        f"[{'PASS' if ok else 'FAIL'}] {name}: "
        f"is_feasible={got_f} (expected {feasible}), "
        f"fails_only_on_drive_time={got_d} (expected {only_drive})"
    )


at_limit = DRIVE_LIMIT - TRIP  # trip ends exactly at DRIVE_LIMIT
over_limit = at_limit + 1.0  # trip ends 1 s after DRIVE_LIMIT

check("all conditions hold", vehicle(), True, False)
check("condition 1: vehicle en_route", vehicle(status="en_route"), False, False)
check("condition 1: vehicle on_break", vehicle(status="on_break"), False, False)
check("condition 2: capacity too small", vehicle(capacity=3.5), False, False)
check("condition 2: capacity equals tonnage", vehicle(capacity=5.0), True, False)
check("condition 3: trip ends exactly at DRIVE_LIMIT",
      vehicle(drive_time=at_limit), True, False)
check("condition 3: trip exceeds DRIVE_LIMIT",
      vehicle(drive_time=over_limit), False, True)
check("conditions 2 and 3 fail",
      vehicle(capacity=3.5, drive_time=over_limit), False, False)
check("conditions 1 and 3 fail",
      vehicle(status="en_route", drive_time=over_limit), False, False)
