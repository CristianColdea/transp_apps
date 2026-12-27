"""Check which orders stay unserved in the scarcity sweep, and why.

Repeats six runs of the sweep (20, 25 and 30 vehicles, both policies) with the
seeds of dispatch.py. For each run it counts the unserved orders per tonnage
class, and how often a vehicle of the largest class carried an order that a
smaller class could have carried. Nothing in dispatch.py is changed.

Writes results/unserved_by_class.csv.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import osmnx as ox
import pandas as pd

from dispatch import (
    CAPACITIES,
    DEPOT,
    GRAPHML_PATH,
    HORIZON,
    MIN_TONNAGE,
    N_CANDIDATES,
    N_JAMS,
    N_ORDERS,
    PLACE,
    SEED,
    FleetState,
    Policy,
    baseline_policy,
    build_network,
    build_travel_time_matrix,
    dispatch_policy,
    generate_jams,
    generate_orders,
    make_fleet,
    run_simulation,
    sample_candidates,
)

FLEET_SIZES: list[int] = [20, 25, 30]
POLICIES: dict[str, Policy] = {
    "dispatcher": dispatch_policy,
    "baseline": baseline_policy,
}

logger = logging.getLogger(__name__)


def smallest_class(tonnage: float) -> float:
    """Return the smallest vehicle capacity that can carry the tonnage."""
    return min(c for c in CAPACITIES if c >= tonnage)


def summarize(state: FleetState) -> dict[str, Any]:
    """Count unserved orders per class and the use of the largest vehicles.

    Args:
        state: Fleet state after run_simulation.

    Returns:
        One row of results: number of largest vehicles, unserved orders per
        smallest sufficient class, and trips of the largest vehicles split
        into orders that needed them and orders that did not.
    """
    largest = max(CAPACITIES)
    row: dict[str, Any] = {
        "largest_vehicles": sum(
            v.capacity == largest for v in state.vehicles.values()
        )
    }
    unserved = [o for i, o in state.orders.items() if i not in state.completed]
    for c in CAPACITIES:
        row[f"unserved_{c}t"] = sum(smallest_class(o.tonnage) == c for o in unserved)
    needed = [
        smallest_class(state.orders[d["order_id"]].tonnage) == largest
        for _, kind, d in state.log
        if kind == "assignment_issued"
        and state.vehicles[d["vehicle_id"]].capacity == largest
    ]
    row["largest_trips_needed"] = sum(needed)
    row["largest_trips_not_needed"] = len(needed) - sum(needed)
    return row


def main() -> None:
    """Build the scenario of dispatch.py, run the six cases, write the table."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    results = Path("results")
    results.mkdir(exist_ok=True)

    G = build_network(PLACE, GRAPHML_PATH)
    base_node = int(ox.distance.nearest_nodes(G, X=DEPOT[1], Y=DEPOT[0]))
    candidates = sample_candidates(G, N_CANDIDATES, base_node, SEED)
    key_nodes = [base_node] + candidates
    tt0, index = build_travel_time_matrix(G, key_nodes)
    horizon = float(HORIZON)
    orders = generate_orders(
        candidates, tt0, index, base_node, N_ORDERS, horizon,
        MIN_TONNAGE, CAPACITIES, SEED + 1,
    )
    jams = generate_jams(G, candidates, N_JAMS, horizon, SEED + 3)
    for c in CAPACITIES:
        count = sum(smallest_class(o.tonnage) == c for o in orders)
        logger.info("Orders whose smallest sufficient class is %.1f t: %d", c, count)

    rows: list[dict[str, Any]] = []
    for n_vehicles in FLEET_SIZES:
        for name, policy in POLICIES.items():
            fleet = make_fleet(n_vehicles, base_node, CAPACITIES, SEED + 2)
            state = FleetState(vehicles={v.id: v for v in fleet})
            run_simulation(
                state, orders, jams, policy, G, tt0, index, key_nodes, horizon
            )
            rows.append(
                {"n_vehicles": n_vehicles, "policy": name, **summarize(state)}
            )
            logger.info("Finished: %d vehicles, %s", n_vehicles, name)

    table = pd.DataFrame(rows)
    table.to_csv(results / "unserved_by_class.csv", index=False)
    logger.info("\n%s", table.to_string(index=False))


if __name__ == "__main__":
    main()
