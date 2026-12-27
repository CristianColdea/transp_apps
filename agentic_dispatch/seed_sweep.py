"""Repeat the scarcity sweep of experiments.py for ten independent scenarios.

Every result of experiments.py rests on one random scenario (SEED = 42). This
script repeats the sweep for ten master seeds. For each one it redraws the
candidate nodes, orders, fleet and jams with the rule of dispatch.py: seed,
seed + 1, seed + 2 and seed + 3. The road network and the depot stay the same.
The master seeds are 10 apart, so no derived seed is used twice.

Both policies always face the same scenario, so the results are compared as
paired differences, dispatcher minus baseline. Negative values favour the
dispatcher.

Writes two files:

- results/seeds.csv: one row per (seed, n_vehicles, policy), rewritten after
  every seed, so an interrupted run keeps the finished seeds;
- results/seeds_summary.csv: one row per (n_vehicles, measure) with the mean,
  spread and 95 % confidence interval of the differences.

Nothing in dispatch.py, experiments.py or check_unserved.py is changed.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from scipy import stats

from check_unserved import summarize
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
    build_network,
    build_travel_time_matrix,
    compute_metrics,
    generate_jams,
    generate_orders,
    make_fleet,
    run_simulation,
    sample_candidates,
)
from experiments import (
    POLICIES,
    SWEEP,
    censored_mean_time_in_system_min,
    count_log_events,
    mean_empty_drive_min,
)

N_SEEDS: int = 10
SEED_STEP: int = 10
SEEDS: list[int] = [SEED + SEED_STEP * k for k in range(N_SEEDS)]
MEASURES: list[str] = [
    "censored_mean_time_in_system_min",
    "unserved_orders",
    f"unserved_{max(CAPACITIES)}t",
    "mean_empty_drive_min",
    "largest_trips_not_needed",
]
RESULTS_DIR: Path = Path("results")

logger = logging.getLogger(__name__)


def run_seed(G: nx.MultiDiGraph[int], base_node: int, seed: int) -> list[dict[str, Any]]:
    """Run the whole sweep, both policies, for one master seed.

    Args:
        G: Road network; never modified.
        base_node: OSM node id of the depot.
        seed: Master seed; candidates, orders, fleet and jams use seed,
            seed + 1, seed + 2 and seed + 3.

    Returns:
        One row per (n_vehicles, policy).
    """
    horizon = float(HORIZON)
    candidates = sample_candidates(G, N_CANDIDATES, base_node, seed)
    key_nodes = [base_node] + candidates
    tt0, index = build_travel_time_matrix(G, key_nodes)
    orders = generate_orders(
        candidates, tt0, index, base_node, N_ORDERS, horizon,
        MIN_TONNAGE, CAPACITIES, seed + 1,
    )
    jams = generate_jams(G, candidates, N_JAMS, horizon, seed + 3)

    rows: list[dict[str, Any]] = []
    for n_vehicles in SWEEP:
        for name, policy in POLICIES.items():
            fleet = make_fleet(n_vehicles, base_node, CAPACITIES, seed + 2)
            state = FleetState(vehicles={v.id: v for v in fleet})
            run_simulation(
                state, orders, jams, policy, G, tt0, index, key_nodes, horizon
            )
            rows.append(
                {
                    "seed": seed,
                    "n_vehicles": n_vehicles,
                    "policy": name,
                    **compute_metrics(state),
                    "censored_mean_time_in_system_min": (
                        censored_mean_time_in_system_min(state)
                    ),
                    "mean_empty_drive_min": mean_empty_drive_min(state),
                    "breaks": count_log_events(state, "break_started"),
                    "escalations": count_log_events(state, "escalation"),
                    "drain_cap_hit": state.end_time == horizon + DRAIN_LIMIT,
                    **summarize(state),
                }
            )
    return rows


def summarize_differences(table: pd.DataFrame) -> pd.DataFrame:
    """Summarize the paired differences, dispatcher minus baseline.

    Args:
        table: Rows of run_seed for all seeds.

    Returns:
        One row per (n_vehicles, measure): mean of each policy; mean, sample
        standard deviation, minimum and maximum of the differences; the 95 %
        confidence interval of their mean (Student's t); and the number of
        seeds in which the dispatcher is lower, equal and higher.
    """
    rows: list[dict[str, Any]] = []
    for n_vehicles in SWEEP:
        part = table[table["n_vehicles"] == n_vehicles]
        disp = part[part["policy"] == "dispatcher"].sort_values("seed")
        base = part[part["policy"] == "baseline"].sort_values("seed")
        for measure in MEASURES:
            d = disp[measure].to_numpy(dtype=np.float64)
            b = base[measure].to_numpy(dtype=np.float64)
            diff = d - b
            n = len(diff)
            sd = float(diff.std(ddof=1)) if n > 1 else math.nan
            half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
            mean = float(diff.mean())
            rows.append(
                {
                    "n_vehicles": n_vehicles,
                    "measure": measure,
                    "dispatcher_mean": float(d.mean()),
                    "baseline_mean": float(b.mean()),
                    "diff_mean": mean,
                    "diff_sd": sd,
                    "diff_min": float(diff.min()),
                    "diff_max": float(diff.max()),
                    "ci95_low": mean - half,
                    "ci95_high": mean + half,
                    "seeds_lower": int((diff < 0).sum()),
                    "seeds_equal": int((diff == 0).sum()),
                    "seeds_higher": int((diff > 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def check_reference(rows: list[dict[str, Any]], path: Path) -> None:
    """Compare the rows of the original seed with results/scarcity.csv.

    Logs whether they agree; a difference means that the network, the code or
    a parameter has changed since experiments.py was run.

    Args:
        rows: Rows of run_seed for SEED, in the order of SWEEP and POLICIES.
        path: The scarcity.csv written by experiments.py.
    """
    if not path.exists():
        logger.warning("Reference check skipped: %s not found", path)
        return
    old = pd.read_csv(path)
    new = pd.DataFrame(rows)
    keys = ["n_vehicles", "policy"]
    values = ["unserved_orders", "censored_mean_time_in_system_min"]
    same = old[keys].equals(new[keys]) and bool(
        np.allclose(old[values].to_numpy(), new[values].to_numpy(), rtol=1e-9)
    )
    if same:
        logger.info("Reference check passed: seed %d matches %s", SEED, path)
    else:
        logger.warning("Reference check FAILED: seed %d differs from %s", SEED, path)


def main() -> None:
    """Run all seeds and write the detailed and the summary table."""
    RESULTS_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                RESULTS_DIR / "seed_sweep.log", mode="w", encoding="utf-8"
            ),
        ],
        force=True,
    )
    # The drain cap is expected in small fleets; hide its repeated warnings.
    logging.getLogger("dispatch").setLevel(logging.ERROR)

    G = build_network(PLACE, GRAPHML_PATH)
    base_node = int(ox.distance.nearest_nodes(G, X=DEPOT[1], Y=DEPOT[0]))

    rows: list[dict[str, Any]] = []
    for k, seed in enumerate(SEEDS, start=1):
        start = time.perf_counter()
        seed_rows = run_seed(G, base_node, seed)
        rows.extend(seed_rows)
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "seeds.csv", index=False)
        logger.info(
            "Seed %d finished (%d of %d) in %.0f s",
            seed, k, len(SEEDS), time.perf_counter() - start,
        )
        if seed == SEED:
            check_reference(seed_rows, RESULTS_DIR / "scarcity.csv")

    summary = summarize_differences(pd.DataFrame(rows))
    summary.to_csv(RESULTS_DIR / "seeds_summary.csv", index=False)
    for measure in MEASURES:
        part = summary[summary["measure"] == measure].drop(columns="measure")
        logger.info(
            "%s, dispatcher minus baseline:\n%s",
            measure,
            part.to_string(index=False, float_format="%.2f"),
        )
    logger.info("Results written to %s", RESULTS_DIR.resolve())


if __name__ == "__main__":
    main()
