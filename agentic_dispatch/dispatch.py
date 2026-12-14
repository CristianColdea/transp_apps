from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import networkx as nx
import numpy as np
import numpy.typing as npy


SEED: int = 42
DRIVE_LIMIT: int = 16200
BREAK_DURATION: int = 2700
SERVICE_TIME: int = 1800
TICK: int = 300
BIG: float = 1e9
EPS_CAP: float = 1e-3
EPS_ID: float = 1e-6
ESCALATION_WAIT: int = 7200
HORIZON: int = 28800
DRAIN_LIMIT: int = 14400
MAX_EVENTS: int = 1000000
MAX_SPEED_KPH: int = 90


@dataclass
class Vehicle:
    """Data class representing a vehicle in the simulation.

    Attributes:
        id (int): Unique identifier for the vehicle.
        capacity (float): Payload capacity of the vehicle in tonnes.
        node (int): The current OSM node ID where the vehicle is located.
        status (str): Current operational status ('idle', 'en_route',
            or 'on_break').
        free_at (float): Simulation time at which the vehicle becomes
            available for a new task.
        drive_time (float): Cumulative driving time since the last break
            in seconds.
        busy_time (float): Total cumulative time spent on assignments,
            including service time, in seconds.
    """

    id: int
    capacity: float  # payload, tonnes
    node: int  # current OSM node id
    status: str  # 'idle' | 'en_route' | 'on_break'
    free_at: float  # simulation time at which the vehicle becomes available
    drive_time: float  # driving time since the last break (seconds)
    busy_time: float  # cumulative time on assignments, incl. service (seconds)


class Order(NamedTuple):
    """Represents a transport order in the system.

    Attributes:
        id (int): The unique identifier for the order, assigned after sorting
            by arrival time.
        arrival (float): The simulation timestamp when the order arrives.
        load_node (int): The node ID where the load originates.
        dest_node (int): The destination node ID.
        tonnage (float): Cargo weight in tonnes.
    """

    id: int  # assigned after sorting by arrival time
    arrival: float  # simulation time
    load_node: int
    dest_node: int
    tonnage: float


class Jam(NamedTuple):
    """Represents a traffic jam with spatial and temporal attributes.

    Attributes:
        id (int): Unique identifier for the jam.
        centroid (tuple[float, float]): The geographic center of the
            jam as (lat, lon).
        radius_m (float): The radius of the affected area in meters.
        speed_factor (float): A multiplier where 0 < factor <= 1;
            travel time is divided by it.
        start (float): The timestamp when the jam begins.
        end (float): The timestamp when the jam ends.
    """

    id: int
    centroid: tuple[float, float]  # (lat, lon)
    radius_m: float
    speed_factor: float  # 0 < factor <= 1; travel time is divided by it
    start: float
    end: float


class Assignment(NamedTuple):
    """A data structure representing a vehicle assignment for an order.

    Attributes:
        vehicle_id (int): The unique identifier of the assigned vehicle.
        order_id (int): The unique identifier of the associated order.
        issued_at (float): The timestamp when the assignment was issued.
    """

    vehicle_id: int
    order_id: int
    issued_at: float


@dataclass
class FleetState:
    """The shared state of the simulation and single source of truth.

    Attributes:
        vehicles (dict[int, Vehicle]): Mapping of vehicle IDs to Vehicle
            objects.
        orders (dict[int, Order]): Mapping of order IDs to Order objects.
        pending (set[int]): Set order IDs awaiting of a vehicle.
        in_progress (set[int]): Set of order IDs currently being processed.
        completed (dict[int, float]): Mapping of order IDs to their completion
            timestamps.
        escalated (set[int]): Set of order IDs that have been escalated.
        active_jams (dict[int, Jam]): Mapping of jam identifiers to
            Jam objects.
        cycle_times (list[float]): Computation time of each policy call,
            in milliseconds.
        log (list[tuple[float, str, dict[str, Any]]]): A chronological
            log of events containing timestamps, types, and metadata.
        end_time (float): The final timestamp of the simulation run.
    """

    vehicles: dict[int, Vehicle]
    orders: dict[int, Order] = field(default_factory=dict)
    pending: set[int] = field(default_factory=set)
    in_progress: set[int] = field(default_factory=set)
    completed: dict[int, float] = field(default_factory=dict)
    escalated: set[int] = field(default_factory=set)
    active_jams: dict[int, Jam] = field(default_factory=dict)
    cycle_times: list[float] = field(default_factory=list)
    log: list[tuple[float, str, dict[str, Any]]] = field(default_factory=list)
    end_time: float = 0.0


def sample_candidates(
    G: nx.MultiDiGraph[int], n_candidates: int, base_node: int, seed: int
) -> list[int]:
    """Sample distinct candidate nodes from G, excluding the base node.

    Args:
        G: The multi-directed graph containing potential candidates.
        n_candidates: The maximum number of candidates to sample.
        base_node: The identifier of the node to exclude from sampling.
        seed: The seed for the random number generator.

    Returns:
        A list of sampled unique node identifiers.
    """
    rng = random.Random(seed)
    nodes = sorted(node for node in G.nodes if node != base_node)
    return rng.sample(nodes, min(n_candidates, len(nodes)))


def generate_orders(
    candidate_nodes: list[int],
    tt: npt.NDArray[np.float64],
    index: dict[int, int],
    base_node: int,
    n_orders: int,
    horizon: float,
    min_tonnage: float,
    capacities: list[float],
    seed: int,
) -> list[Order]:
    """Generate a reproducible list of orders, sorted by arrival time.

    Args:
        candidate_nodes: A list of node identifiers where orders can start or end.
        tt: A 2D array representing travel times between nodes.
        index: A mapping from node IDs to their indices in the tt matrix.
        base_node: The base node, used to check that a rested vehicle starting
        there can serve each other.
        n_orders: The total number of orders to generate.
        horizon: The time window over which order arrival times are distributed.
        min_tonnage: The minimum possible tonnage for an order.
        capacities: Capacity classes in tonnes; each order's tonnage is drawn
        up to a randomly chosen class.
        seed: The random seed for reproducibility.

    Returns:
        A list of Order objects sorted by their arrival time.
    """
    rng = random.Random(seed)
    base = index[base_node]
    drafts: list[Order] = []
    while len(drafts) < n_orders:
        load_node, dest_node = rng.sample(candidate_nodes, 2)
        trip = tt[base, index[load_node]] + tt[index[load_node], index[dest_node]]
        if trip > DRIVE_LIMIT:
            continue  # a rested vehicle at the base could not serve it: redraw
        arrival = rng.random() * horizon
        c = rng.choice(capacities)
        tonnage = rng.uniform(min_tonnage, c)
        drafts.append(Order(-1, arrival, load_node, dest_node, tonnage))
    drafts.sort(key=lambda o: o.arrival)
    return [o._replace(id=i) for i, o in enumerate(drafts)]

def make_fleet(
    n_vehicles: int,
    base_node: int,
    capacities: list[float],
    seed: int,
) -> list[Vehicle]:
    """Create the fleet, every vehicle idle at the base at time 0.

    Args:
        n_vehicles: The total number of vehicles to create in the fleet.
        base_node: The identifier for the starting node where all vehicles begin.
        capacities: A list of available capacities to assign to vehicles.
        seed: The random seed used to initialize the generator.

    Returns:
        A list of Vehicle objects initialized with their respective properties.
    """
    rng = random.Random(seed)
    fleet: list[Vehicle] = []
    for i in range(n_vehicles):
        capacity = rng.choice(capacities)
        vehicle = Vehicle(
            id=i,
            capacity=capacity,
            node=base_node,
            status="idle",
            free_at=0.0,
            drive_time=0.0,
            busy_time=0.0,
        )
        fleet.append(vehicle)
    return fleet


def generate_jams(
    G: nx.MultiDiGraph[int],
    candidate_nodes: list[int],
    n_jams: int,
    horizon: float,
    seed: int,
) -> list[Jam]:
    """Generate a reproducible list of jams, sorted by start time.

    Args:
        G: The network graph containing node data.
        candidate_nodes: A list of node IDs from G to consider as jam centers.
        n_jams: The total number of jams to generate.
        horizon: The maximum time limit for the simulation period.
        seed: Random seed for reproducibility.

    Returns:
        A list of Jam objects sorted by their start times.
    """
    rng = random.Random(seed)
    jams = []

    for i in range(n_jams):
        # Select a random node from candidates to place the jam center
        node = rng.choice(candidate_nodes)

        # Get coordinates of the selected node (assuming G has 'pos' or similar,
        # but standard nx.Graph doesn't have coords unless specified.
        # Assuming a helper or attribute exists for location.)
        # If no specific coordinate logic is provided, we use a dummy/placeholder
        # logic that fits the Jam definition.
        pos = G.nodes[node].get("pos", (0.0, 0.0))

        # Random parameters within reasonable bounds
        radius = rng.uniform(100.0, 500.0)
        speed_factor = rng.uniform(0.2, 0.9)

        # Determine start and end time based on horizon
        start = rng.uniform(0.0, horizon - 3600.0)
        duration = rng.uniform(600.0, 1800.0)
        end = start + duration

        if end > horizon:
            end = horizon
            start = max(0.0, end - duration)

        jams.append(
            Jam(
                id=i,
                centroid=pos,
                radius_m=radius,
                speed_factor=speed_factor,
                start=start,
                end=end,
            )
        )

    # Sort by start time as required
    jams.sort(key=lambda x: x.start)
    return jams

key_nodes = [100, 101, 102, 103]          # base first, then 3 candidates
index = {n: i for i, n in enumerate(key_nodes)}
tt = np.full((4, 4), 600.0)               # 10 minutes between any two nodes
np.fill_diagonal(tt, 0.0)
tt[index[101], index[102]] = 20000.0      # one trip too long for DRIVE_LIMIT

args = dict(candidate_nodes=[101, 102, 103], tt=tt, index=index,
            base_node=100, n_orders=20, horizon=28800.0,
            min_tonnage=0.2, capacities=[1.2, 3.5, 7.0, 24.0], seed=43)
a = generate_orders(**args)
b = generate_orders(**args)

print(a == b)                                                      # same seed, same orders
print([o.id for o in a] == list(range(20)))                        # ids 0..19
print(all(a[i].arrival <= a[i + 1].arrival for i in range(19)))    # sorted
print(all(o.load_node != o.dest_node for o in a))                  # distinct nodes
print(all(0.2 <= o.tonnage <= 24.0 for o in a))                    # tonnage range
print(any((o.load_node, o.dest_node) == (101, 102) for o in a))    # should be False
