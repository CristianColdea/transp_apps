"""Run the scarcity sweep and scale test experiments for the dispatch demonstrator.

Performs the shared network and travel-time matrix setup once (identical to
``dispatch.main``), then runs two experiments comparing ``dispatch_policy``
against ``baseline_policy`` and writes all results as CSV files under
``results/``:

1. Scarcity sweep (``results/scarcity.csv``, ``results/scarcity_diff.csv``):
   sweeps fleet size across ``SWEEP`` on a shared set of orders and jams,
   recording performance metrics, break and escalation counts, end time,
   drain-cap status, the censored mean time in system and mean empty
   driving, the dispatcher-minus-baseline differences for every fleet size,
   and the plain mean time-in-system difference for comparable
   (zero-unserved) runs.
2. Scale test (``results/scale.csv``):
   scales fleet size and order count together across ``SCALE`` on the same
   jams, recording performance metrics, drain-cap status, and total
   wall-clock time per ``run_simulation`` call.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import numpy.typing as npt
import osmnx as ox
import pandas as pd

from dispatch import (
    CAPACITIES,
    DEPOT,
    DRAIN_LIMIT,
    GRAPHML_PATH,
    HORIZON,
    MIN_TONNAGE,
    N_CANDIDATES,
    N_JAMS,
    N_ORDERS,
    PLACE,
    SEED,
    FleetState,
    Jam,
    Order,
    Policy,
    baseline_policy,
    build_network,
    build_travel_time_matrix,
    compute_metrics,
    dispatch_policy,
    generate_jams,
    generate_orders,
    make_fleet,
    run_simulation,
    sample_candidates,
)

SWEEP: list[int] = [10, 15, 20, 25, 30, 35, 40, 50]
SCALE: list[tuple[int, int]] = [(50, 300), (100, 600), (250, 1500)]
RESULTS_DIR: Path = Path("results")
LOG_FILE: str = "experiments.log"

POLICIES: dict[str, Policy] = {
    "dispatcher": dispatch_policy,
    "baseline": baseline_policy,
}

logger = logging.getLogger(__name__)


def count_log_events(state: FleetState, record_type: str) -> int:
    """Count entries of a given record type in a simulation state's log.

    Args:
        state: Completed fleet state whose ``log`` is inspected.
        record_type: Event record type string (e.g. ``'break_started'`` or
            ``'escalation'``).

    Returns:
        Number of log records matching ``record_type``.
    """
    return sum(1 for _, kind, _ in state.log if kind == record_type)


def mean_empty_drive_min(state: FleetState) -> float:
    """Mean driving time to the loading point per assignment, in minutes.

    This is the part of each trip the policy controls: the leg from the
    vehicle's position to the loading node.

    Args:
        state: Completed fleet state whose ``log`` is inspected.

    Returns:
        Mean of ``t_to_load`` over all ``assignment_issued`` records, in
        minutes; nan if no assignment was issued.
    """
    legs = [
        float(details["t_to_load"])
        for _, kind, details in state.log
        if kind == "assignment_issued"
    ]
    return sum(legs) / len(legs) / 60.0 if legs else math.nan


def censored_mean_time_in_system_min(state: FleetState) -> float:
    """Mean time in system over all arrived orders, unserved ones included.

    A completed order counts from arrival to delivery; an unserved order
    counts from arrival to ``state.end_time``. For unserved orders this is a
    lower bound, the same kind for both policies, so the value can be
    compared even when the drain cap was hit.

    Args:
        state: Completed fleet state.

    Returns:
        Mean time in system in minutes; nan if no order arrived.
    """
    if not state.orders:
        return math.nan
    total = sum(
        state.completed.get(order_id, state.end_time) - order.arrival
        for order_id, order in state.orders.items()
    )
    return total / len(state.orders) / 60.0


def run_scarcity_sweep(
    G: nx.MultiDiGraph[int],
    tt0: npt.NDArray[np.float64],
    index: dict[int, int],
    key_nodes: list[int],
    base_node: int,
    orders: list[Order],
    jams: list[Jam],
    horizon: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Experiment 1: sweep fleet size across SWEEP for both policies.

    Every run shares the same ``orders`` and ``jams``, and starts from a fresh
    fleet generated with ``make_fleet(n_vehicles, base_node, CAPACITIES, SEED + 2)``.

    Args:
        G: Original road network (unmodified).
        tt0: Jam-free travel-time matrix over ``key_nodes``.
        index: Mapping from OSM node ID to row/column position in ``tt0``.
        key_nodes: Base node followed by candidate nodes.
        base_node: OSM node ID of the depot.
        orders: Shared list of orders for the sweep.
        jams: Shared list of traffic jams.
        horizon: Order arrival window in seconds.

    Returns:
        A tuple ``(scarcity_df, diff_df)`` where ``scarcity_df`` has one row
        per ``(n_vehicles, policy)`` and ``diff_df`` has one row per
        ``n_vehicles`` with the dispatcher-minus-baseline differences in 
        unserved orders, censored mean time in system and mean empty driving
        for every fleet size, and in mean time in system when both runs have
        zero unserved orders.
    """
    drain_cap = horizon + DRAIN_LIMIT
    rows: list[dict[str, Any]] = []
    diff_rows: list[dict[str, Any]] = []

    for n_vehicles in SWEEP:
        metrics_by_policy: dict[str, dict[str, float]] = {}
        for policy_name, policy in POLICIES.items():
            fleet = make_fleet(n_vehicles, base_node, CAPACITIES, SEED + 2)
            state = FleetState(vehicles={v.id: v for v in fleet})
            t0 = time.perf_counter()
            run_simulation(
                state, orders, jams, policy, G, tt0, index, key_nodes, horizon
            )
            elapsed = time.perf_counter() - t0
            metrics = compute_metrics(state)
            empty_drive = mean_empty_drive_min(state)
            censored_tis = censored_mean_time_in_system_min(state)
            metrics_by_policy[policy_name] = {
                **metrics,
                "censored_mean_time_in_system_min": censored_tis,
                "mean_empty_drive_min": empty_drive,
            }

            breaks = count_log_events(state, "break_started")
            escalations = count_log_events(state, "escalation")
            drain_cap_hit = state.end_time == drain_cap

            logger.info(
                "Scarcity sweep n=%d policy=%s: mean_tis=%.2f min, unserved=%d, "
                "empty_drive=%.2f min, breaks=%d, escalations=%d, "
                "drain_cap_hit=%s (%.2f s)",
                n_vehicles,
                policy_name,
                metrics["mean_time_in_system_min"],
                int(metrics["unserved_orders"]),
                empty_drive,
                breaks,
                escalations,
                drain_cap_hit,
                elapsed,
            )

            rows.append(
                {
                    "n_vehicles": n_vehicles,
                    "policy": policy_name,
                    **metrics,
                    "censored_mean_time_in_system_min": censored_tis,
                    "mean_empty_drive_min": empty_drive,
                    "breaks": breaks,
                    "escalations": escalations,
                    "end_time": state.end_time,
                    "drain_cap_hit": drain_cap_hit,
                }
            )

        disp = metrics_by_policy["dispatcher"]
        base = metrics_by_policy["baseline"]
        comparable = disp["unserved_orders"] == 0.0 and base["unserved_orders"] == 0.0
        diff: float | None = (
            disp["mean_time_in_system_min"] - base["mean_time_in_system_min"]
            if comparable
            else None
        )
        diff_rows.append(
            {
                "n_vehicles": n_vehicles,
                "diff_mean_time_in_system_min": diff,
                "comparable": comparable,
                "diff_censored_mean_time_in_system_min": (
                    disp["censored_mean_time_in_system_min"]
                    - base["censored_mean_time_in_system_min"]
                ),
                "diff_mean_empty_drive_min": (
                    disp["mean_empty_drive_min"] - base["mean_empty_drive_min"]
                ),
                "diff_unserved_orders": (
                    disp["unserved_orders"] - base["unserved_orders"]
                ),
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(diff_rows)


def run_scale_test(
    G: nx.MultiDiGraph[int],
    tt0: npt.NDArray[np.float64],
    index: dict[int, int],
    key_nodes: list[int],
    candidates: list[int],
    base_node: int,
    jams: list[Jam],
    horizon: float,
) -> pd.DataFrame:
    """Run Experiment 2: scale fleet size and order count across SCALE.

    For each ``(n_vehicles, n_orders)`` pair in ``SCALE``, generates ``n_orders``
    orders with seed ``SEED + 1`` and runs both policies on the shared ``jams``,
    timing the full ``run_simulation`` call.

    Args:
        G: Original road network (unmodified).
        tt0: Jam-free travel-time matrix over ``key_nodes``.
        index: Mapping from OSM node ID to row/column position in ``tt0``.
        key_nodes: Base node followed by candidate nodes.
        candidates: Candidate OSM node IDs for order generation.
        base_node: OSM node ID of the depot.
        jams: Shared list of traffic jams.
        horizon: Order arrival window in seconds.

    Returns:
        DataFrame with one row per ``(n_vehicles, n_orders, policy)`` containing
        the five metrics, ``drain_cap_hit``, and ``wall_time_s``.
    """
    drain_cap = horizon + DRAIN_LIMIT
    rows: list[dict[str, Any]] = []

    for n_vehicles, n_orders in SCALE:
        orders = generate_orders(
            candidates,
            tt0,
            index,
            base_node,
            n_orders,
            horizon,
            MIN_TONNAGE,
            CAPACITIES,
            SEED + 1,
        )
        for policy_name, policy in POLICIES.items():
            fleet = make_fleet(n_vehicles, base_node, CAPACITIES, SEED + 2)
            state = FleetState(vehicles={v.id: v for v in fleet})
            t0 = time.perf_counter()
            run_simulation(
                state, orders, jams, policy, G, tt0, index, key_nodes, horizon
            )
            wall_time_s = time.perf_counter() - t0
            metrics = compute_metrics(state)
            drain_cap_hit = state.end_time == drain_cap

            logger.info(
                "Scale test n_vehicles=%d n_orders=%d policy=%s: "
                "max_cycle=%.2f ms, wall_time=%.2f s, drain_cap_hit=%s",
                n_vehicles,
                n_orders,
                policy_name,
                metrics["max_cycle_ms"],
                wall_time_s,
                drain_cap_hit,
            )

            rows.append(
                {
                    "n_vehicles": n_vehicles,
                    "n_orders": n_orders,
                    "policy": policy_name,
                    **metrics,
                    "drain_cap_hit": drain_cap_hit,
                    "wall_time_s": wall_time_s,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    """Perform shared setup, run both experiments, and write CSV outputs."""
    Path("data").mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                RESULTS_DIR / LOG_FILE, mode="w", encoding="utf-8"
            ),
        ],
        force=True
    )

    G = build_network(PLACE, GRAPHML_PATH)
    logger.info("Network: %d nodes, %d edges", len(G), G.number_of_edges())
    base_node = int(ox.distance.nearest_nodes(G, X=DEPOT[1], Y=DEPOT[0]))
    candidates = sample_candidates(G, N_CANDIDATES, base_node, SEED)
    key_nodes = [base_node] + candidates
    t0 = time.perf_counter()
    tt0, index = build_travel_time_matrix(G, key_nodes)
    logger.info(
        "Base node %d; travel-time matrix %s built in %.2f s",
        base_node,
        tt0.shape,
        time.perf_counter() - t0,
    )

    horizon = float(HORIZON)
    jams = generate_jams(G, candidates, N_JAMS, horizon, SEED + 3)

    logger.info("Starting Experiment 1: scarcity sweep (%s)", SWEEP)
    sweep_orders = generate_orders(
        candidates,
        tt0,
        index,
        base_node,
        N_ORDERS,
        horizon,
        MIN_TONNAGE,
        CAPACITIES,
        SEED + 1,
    )
    scarcity_df, diff_df = run_scarcity_sweep(
        G, tt0, index, key_nodes, base_node, sweep_orders, jams, horizon
    )
    scarcity_df.to_csv(RESULTS_DIR / "scarcity.csv", index=False)
    diff_df.to_csv(RESULTS_DIR / "scarcity_diff.csv", index=False)
    logger.info("Experiment 1 results:\n%s", scarcity_df.to_string(index=False))
    logger.info("Experiment 1 diffs:\n%s", diff_df.to_string(index=False))

    logger.info("Starting Experiment 2: scale test (%s)", SCALE)
    scale_df = run_scale_test(
        G, tt0, index, key_nodes, candidates, base_node, jams, horizon
    )
    scale_df.to_csv(RESULTS_DIR / "scale.csv", index=False)
    logger.info("Experiment 2 results:\n%s", scale_df.to_string(index=False))
    logger.info("All experiment outputs written to %s", RESULTS_DIR.resolve())


if __name__ == "__main__":
    main()
