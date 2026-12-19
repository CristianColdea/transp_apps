from __future__ import annotations

from typing import Any

import numpy as np

from dispatch import (
    BREAK_DURATION,
    DRIVE_LIMIT,
    ESCALATION_WAIT,
    SERVICE_TIME,
    Assignment,
    FleetState,
    Jam,
    Order,
    Vehicle,
    apply_assignment,
    escalate_waiting,
    on_break_end,
    on_jam_end,
    on_jam_start,
    on_order_arrival,
    on_vehicle_free,
    start_break,
)

# Fake network: 3 nodes; BASE -> LOAD 1000 s, LOAD -> DEST 2000 s.
BASE, LOAD, DEST = 100, 101, 102
index = {BASE: 0, LOAD: 1, DEST: 2}
tt = np.array(
    [
        [0.0, 1000.0, 2500.0],
        [1100.0, 0.0, 2000.0],
        [2600.0, 2100.0, 0.0],
    ],
    dtype=np.float64,
)

SCHEMA: dict[str, set[str]] = {
    "order_arrived": {"order_id"},
    "assignment_issued": {
        "vehicle_id", "order_id", "t_to_load", "t_load_to_dest", "free_at"
    },
    "vehicle_free": {"vehicle_id", "order_id"},
    "break_started": {"vehicle_id", "until"},
    "break_ended": {"vehicle_id"},
    "jam_started": {"jam_id"},
    "jam_ended": {"jam_id"},
    "escalation": {"order_id", "waited"},
}

all_logs: list[tuple[float, str, dict[str, Any]]] = []
returned: list[object] = []  # every time returned by a Component 7 function


def check(name: str, ok: bool) -> None:
    """Print one check result."""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def vehicle(drive_time: float = 0.0, busy_time: float = 0.0) -> Vehicle:
    """An idle vehicle 0 with capacity 7 t at the base."""
    return Vehicle(0, 7.0, BASE, "idle", 0.0, drive_time, busy_time)


def types(state: FleetState) -> list[str]:
    """Record types of state.log, in order."""
    return [record[1] for record in state.log]


# --- 1. apply_assignment -----------------------------------------------------
order = Order(0, 0.0, LOAD, DEST, 5.0)
s1 = FleetState(vehicles={0: vehicle(drive_time=500.0, busy_time=100.0)})
on_order_arrival(s1, order, 0.0)
t_free = apply_assignment(s1, Assignment(0, 0, 3600.0), tt, index, 3600.0)
returned.append(t_free)
v = s1.vehicles[0]
check("apply_assignment returns 3600 + 1000 + 1800 + 2000 = 8400", t_free == 8400.0)
check("vehicle status is en_route", v.status == "en_route")
check("vehicle node is the delivery node", v.node == DEST)
check("vehicle free_at equals the returned time", v.free_at == t_free)
check("drive_time += 3000 (no SERVICE_TIME)", v.drive_time == 500.0 + 3000.0)
check(f"busy_time += 3000 + SERVICE_TIME ({SERVICE_TIME})",
      v.busy_time == 100.0 + 3000.0 + SERVICE_TIME)
check("order moved from pending to in_progress",
      0 not in s1.pending and s1.in_progress == {0})
details = s1.log[-1][2]
check("assignment_issued holds t_to_load 1000 and t_load_to_dest 2000",
      details["t_to_load"] == 1000.0 and details["t_load_to_dest"] == 2000.0)
all_logs += s1.log

# --- 2. on_vehicle_free just below DRIVE_LIMIT -------------------------------
s2 = FleetState(vehicles={0: vehicle(drive_time=DRIVE_LIMIT - 3000.5)})
on_order_arrival(s2, order, 0.0)
apply_assignment(s2, Assignment(0, 0, 0.0), tt, index, 0.0)  # +3000 s driving
print(f"     drive_time after the trip: {s2.vehicles[0].drive_time}")
r2 = on_vehicle_free(s2, 0, 0, 4800.0)
check("below limit: returns None", r2 is None)
check("below limit: vehicle idle", s2.vehicles[0].status == "idle")
check("below limit: order completed at 4800",
      s2.completed == {0: 4800.0} and not s2.in_progress)
check("below limit: no break_started record", "break_started" not in types(s2))
all_logs += s2.log

# --- 3. on_vehicle_free exactly at DRIVE_LIMIT, then on_break_end ------------
s3 = FleetState(vehicles={0: vehicle(drive_time=DRIVE_LIMIT - 3000.0)})
on_order_arrival(s3, order, 0.0)
apply_assignment(s3, Assignment(0, 0, 0.0), tt, index, 0.0)  # +3000 s driving
print(f"     drive_time after the trip: {s3.vehicles[0].drive_time}")
r3 = on_vehicle_free(s3, 0, 0, 4800.0)
returned.append(r3)
check(f"at limit: returns 4800 + BREAK_DURATION ({BREAK_DURATION})",
      r3 == 4800.0 + BREAK_DURATION)
check("at limit: vehicle on_break, free_at = break end",
      s3.vehicles[0].status == "on_break" and s3.vehicles[0].free_at == r3)
check("at limit: vehicle_free written before break_started",
      types(s3)[-2:] == ["vehicle_free", "break_started"])
on_break_end(s3, 0, 7500.0)
check("on_break_end resets drive_time to 0 and sets idle",
      s3.vehicles[0].drive_time == 0.0 and s3.vehicles[0].status == "idle")
returned.append(start_break(s3, 0, 9000.0))  # direct call, as the break rule will
check("start_break called directly returns 9000 + BREAK_DURATION",
      returned[-1] == 9000.0 + BREAK_DURATION)
all_logs += s3.log

# --- 4. escalate_waiting -------------------------------------------------------
NOW = 10000.0
s4 = FleetState(vehicles={0: vehicle()})
on_order_arrival(s4, Order(5, NOW - ESCALATION_WAIT, LOAD, DEST, 1.0), 0.0)  # exact
on_order_arrival(s4, Order(10, NOW - ESCALATION_WAIT - 0.5, LOAD, DEST, 1.0), 0.0)
on_order_arrival(s4, Order(3, NOW - ESCALATION_WAIT - 60.0, LOAD, DEST, 1.0), 0.0)
print(f"     iteration order of pending set: {list(s4.pending)}")
escalate_waiting(s4, NOW)
escalate_waiting(s4, NOW)  # second call: nothing new
esc = [record[2] for record in s4.log if record[1] == "escalation"]
check("waiting exactly ESCALATION_WAIT: not escalated", 5 not in s4.escalated)
check("waiting longer: escalated", s4.escalated == {3, 10})
check("each escalated once over two calls", len(esc) == 2)
check("escalations logged in id order (3, then 10)",
      [d["order_id"] for d in esc] == [3, 10])
check("waited values are 7260 and 7200.5",
      [d["waited"] for d in esc] == [7260.0, 7200.5])
all_logs += s4.log

# --- 5. jams -------------------------------------------------------------------
s5 = FleetState(vehicles={0: vehicle()})
jam = Jam(7, (51.26, 4.358), 1000.0, 0.5, 100.0, 2000.0)
on_jam_start(s5, jam, 100.0)
check("on_jam_start adds the jam", s5.active_jams == {7: jam})
on_jam_end(s5, 7, 2000.0)
check("on_jam_end removes the jam", s5.active_jams == {})
all_logs += s5.log

# --- 6. log schema and plain Python types ------------------------------------
check("all 8 record types occur", {r[1] for r in all_logs} == set(SCHEMA))
check("every record has exactly the schema keys",
      all(r[1] in SCHEMA and set(r[2]) == SCHEMA[r[1]] for r in all_logs))
values: list[object] = [r[0] for r in all_logs]
values += [x for r in all_logs for x in r[2].values()]
check(f"no NumPy type among {len(values)} log values",
      not any(isinstance(x, np.generic) for x in values))
check("every returned time is a plain float",
      all(type(x) is float for x in returned))
