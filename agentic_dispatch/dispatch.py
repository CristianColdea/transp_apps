from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, NamedTuple

import networkx as nx
import numpy as np
import numpy.typing as npt
import osmnx as ox
from scipy.optimize import linear_sum_assignment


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
        pending (set[int]): Set of order IDs awaiting a vehicle.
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


Policy = Callable[
    [FleetState, float, npt.NDArray[np.float64], dict[int, int]], list[Assignment]
]


def build_network(place: str, graphml_path: str) -> nx.MultiDiGraph[int]:
    """Download or load the road network for place.

    If graphml_path already exists, the graph is loaded from it and returned
    unchanged. Otherwise the drivable network for place is downloaded from
    OpenStreetMap and processed in this order: keep only the largest strongly
    connected component, add edge speeds, cap every speed at MAX_SPEED_KPH,
    then add travel times. The result is saved to graphml_path.

    Args:
        place: Place name to geocode and download, e.g. 'Antwerp, Belgium'.
        graphml_path: Path of the GraphML cache file.

    Returns:
        The road network, with 'speed_kph' (km/h) and 'travel_time' (seconds)
        attributes on every edge.
    """
    if Path(graphml_path).exists():
        return ox.load_graphml(graphml_path)
    G = ox.graph_from_place(place, network_type="drive")
    G = ox.truncate.largest_component(G, strongly=True)
    G = ox.add_edge_speeds(G)
    for _, _, data in G.edges(data=True):
        data["speed_kph"] = min(data["speed_kph"], MAX_SPEED_KPH)
    G = ox.add_edge_travel_times(G)
    ox.save_graphml(G, graphml_path)
    return G


def build_travel_time_matrix(
    G: nx.MultiDiGraph[int], key_nodes: list[int]
) -> tuple[npt.NDArray[np.float64], dict[int, int]]:
    """tt[i, j] = travel time in seconds from key_nodes[i] to key_nodes[j].

    Runs one Dijkstra search per key node, weighted by the edge attribute
    'travel_time', and reads the shortest-path lengths to all key nodes.

    Args:
        G: Road network with a 'travel_time' attribute (seconds) on every edge.
        key_nodes: OSM node ids of the base followed by the candidates. Row and
            column order of the matrix follow this list.

    Returns:
        A tuple (tt, index): tt is an n x n float64 matrix of travel times in
        seconds, with n = len(key_nodes); index maps each OSM node id to its
        row and column position in tt.

    Raises:
        ValueError: If a key node cannot be reached from another key node.
            Component 2 makes G strongly connected, so this indicates a bug.
    """
    index = {node: i for i, node in enumerate(key_nodes)}
    n = len(key_nodes)
    tt = np.empty((n, n), dtype=np.float64)
    for i, source in enumerate(key_nodes):
        lengths = nx.single_source_dijkstra_path_length(
            G, source, weight="travel_time"
        )
        for j, target in enumerate(key_nodes):
            if target not in lengths:
                msg = f"key node {target} is unreachable from key node {source}"
                raise ValueError(msg)
            tt[i, j] = lengths[target]
    return tt, index


def jammed_graph(
    G: nx.MultiDiGraph[int], active_jams: dict[int, Jam]
) -> nx.MultiDiGraph[int]:
    """Return a copy of G with travel times slowed down by the active jams.

    An edge is affected by a jam if either of its endpoints lies within
    radius_m of the jam's centroid (great-circle distance in metres, using the
    node attributes y = latitude and x = longitude). The edge's 'travel_time'
    is divided by the jam's speed_factor. If several active jams affect the
    same edge, only the strongest one (the smallest speed_factor) applies.
    G itself is never modified.

    Args:
        G: Road network with 'x', 'y' node attributes and a 'travel_time'
            attribute (seconds) on every edge.
        active_jams: The currently active jams, keyed by jam id.

    Returns:
        A copy of G with the jammed travel times. If active_jams is empty,
        the copy is identical to G.
    """
    H = G.copy()
    if not active_jams:
        return H

    # Node coordinates as arrays, read once per call.
    nodes = list(H.nodes)
    lats = np.array([H.nodes[node]["y"] for node in nodes], dtype=np.float64)
    lons = np.array([H.nodes[node]["x"] for node in nodes], dtype=np.float64)

    # Strongest speed factor per affected node: one distance pass per jam.
    node_factor: dict[int, float] = {}
    for jam in active_jams.values():
        lat, lon = jam.centroid
        dist = ox.distance.great_circle(
            lats, lons, np.full_like(lats, lat), np.full_like(lons, lon)
        )
        for k in np.flatnonzero(dist <= jam.radius_m):
            node = nodes[k]
            node_factor[node] = min(node_factor.get(node, 1.0), jam.speed_factor)

    # An edge takes the strongest factor of the jams covering either endpoint.
    for u, v, data in H.edges(data=True):
        factor = min(node_factor.get(u, 1.0), node_factor.get(v, 1.0))
        if factor < 1.0:
            data["travel_time"] = data["travel_time"] / factor
    return H


def sample_candidates(
    G: nx.MultiDiGraph[int], n_candidates: int, base_node: int, seed: int
) -> list[int]:
    """Sample distinct candidate nodes from G, excluding the base node.

    Args:
        G: The multi-directed graph containing potential candidates.
        n_candidates: The number of candidates to sample.
        base_node: The identifier of the node to exclude from sampling.
        seed: The seed for the random number generator.

    Returns:
        A list of sampled unique node identifiers.

    Raises:
        ValueError: If G has fewer than n_candidates nodes besides the base.
    """
    rng = random.Random(seed)
    nodes = sorted(node for node in G.nodes if node != base_node)
    return rng.sample(nodes, n_candidates)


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
            there can serve each order.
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
        horizon: Order arrival window; jam starts are drawn in [0, horizon).
            A jam may end after it.
        seed: Random seed for reproducibility.

    Returns:
        A list of Jam objects sorted by their start times.
    """
    rng = random.Random(seed)
    drafts: list[Jam] = []
    for _ in range(n_jams):
        node = rng.choice(candidate_nodes)
        centroid = (float(G.nodes[node]["y"]), float(G.nodes[node]["x"]))  # (lat, lon)
        radius_m = rng.uniform(500.0, 2000.0)
        speed_factor = rng.uniform(0.3, 0.7)
        start = rng.random() * horizon
        end = start + rng.uniform(1800.0, 7200.0)
        drafts.append(Jam(-1, centroid, radius_m, speed_factor, start, end))
    drafts.sort(key=lambda j: j.start)
    return [j._replace(id=i) for i, j in enumerate(drafts)]


def _feasibility_conditions(
    vehicle: Vehicle,
    order: Order,
    tt: npt.NDArray[np.float64],
    index: dict[int, int],
) -> tuple[bool, bool, bool]:
    """Evaluate the three feasibility conditions for a vehicle-order pair.

    This is the single definition of the conditions; is_feasible and
    fails_only_on_drive_time both read them from here, so they can never
    disagree.

    Args:
        vehicle: The vehicle to check.
        order: The order to check.
        tt: Travel-time matrix in seconds (Component 3).
        index: Mapping from OSM node id to position in tt.

    Returns:
        A tuple (idle, fits, in_time): condition 1, the vehicle is idle;
        condition 2, its capacity covers the order's tonnage; condition 3,
        the whole trip fits within DRIVE_LIMIT before the mandatory break.
    """
    idle = vehicle.status == "idle"
    fits = vehicle.capacity >= order.tonnage
    t_to_load = tt[index[vehicle.node], index[order.load_node]]
    t_load_to_dest = tt[index[order.load_node], index[order.dest_node]]
    in_time = bool(vehicle.drive_time + t_to_load + t_load_to_dest <= DRIVE_LIMIT)
    return idle, fits, in_time


def is_feasible(
    vehicle: Vehicle,
    order: Order,
    tt: npt.NDArray[np.float64],
    index: dict[int, int],
) -> bool:
    """Return True only if the vehicle can legally and physically serve the order now.

    All three conditions must hold: the vehicle is idle, its capacity is at
    least the order's tonnage, and its driving time since the last break plus
    the trip to the loading node and on to the delivery node does not exceed
    DRIVE_LIMIT. A trip that ends exactly at DRIVE_LIMIT is feasible.

    Args:
        vehicle: The vehicle to check.
        order: The order to check.
        tt: Travel-time matrix in seconds (Component 3).
        index: Mapping from OSM node id to position in tt.

    Returns:
        True if the vehicle can serve the order now, False otherwise.
    """
    idle, fits, in_time = _feasibility_conditions(vehicle, order, tt, index)
    return idle and fits and in_time


def fails_only_on_drive_time(
    vehicle: Vehicle,
    order: Order,
    tt: npt.NDArray[np.float64],
    index: dict[int, int],
) -> bool:
    """Return True if the pair fails only on the driving-time condition.

    Used only by the break rule: the vehicle is idle and large enough, but
    the trip would exceed DRIVE_LIMIT, so rest is the only obstacle.

    Args:
        vehicle: The vehicle to check.
        order: The order to check.
        tt: Travel-time matrix in seconds (Component 3).
        index: Mapping from OSM node id to position in tt.

    Returns:
        True if conditions 1 and 2 hold and condition 3 fails, False
        otherwise.
    """
    idle, fits, in_time = _feasibility_conditions(vehicle, order, tt, index)
    return idle and fits and not in_time


def dispatch_policy(
    state: FleetState,
    now: float,
    tt: npt.NDArray[np.float64],
    index: dict[int, int],
) -> list[Assignment]:
    """Assign idle vehicles to pending orders by solving one assignment problem.

    The regional coordinator's decision step. Rows of the cost matrix are the
    idle vehicles, columns the pending orders, both sorted by id. A feasible
    pair costs the travel time to the loading node plus two tie-breaking
    terms, EPS_CAP * capacity (prefer the smallest sufficient vehicle) and
    EPS_ID * vehicle id (then prefer the lowest id). An infeasible pair costs
    the finite value BIG, so the solver always returns a solution; matched
    pairs with cost >= BIG are discarded afterwards. The state is only read,
    never modified.

    Args:
        state: The shared fleet state.
        now: Current simulation time, stored as issued_at.
        tt: Travel-time matrix in seconds (Component 3).
        index: Mapping from OSM node id to position in tt.

    Returns:
        One Assignment per matched feasible pair, sorted by order_id; an empty
        list if there are no idle vehicles or no pending orders.
    """
    # Step 1: idle vehicles and pending orders, both sorted by id.
    idle = sorted(
        (v for v in state.vehicles.values() if v.status == "idle"),
        key=lambda v: v.id,
    )
    pending = [state.orders[order_id] for order_id in sorted(state.pending)]
    if not idle or not pending:
        return []

    # Step 2: cost matrix; infeasible pairs keep the finite value BIG.
    cost = np.full((len(idle), len(pending)), BIG, dtype=np.float64)
    for r, vehicle in enumerate(idle):
        for c, order in enumerate(pending):
            if is_feasible(vehicle, order, tt, index):
                cost[r, c] = (
                    tt[index[vehicle.node], index[order.load_node]]
                    + EPS_CAP * vehicle.capacity
                    + EPS_ID * vehicle.id
                )

    # Step 3: solve; a rectangular matrix leaves surplus rows or columns free.
    row_ind, col_ind = linear_sum_assignment(cost)

    # Steps 4 and 5: drop infeasible matches, return sorted by order_id.
    assignments = [
        Assignment(vehicle_id=idle[r].id, order_id=pending[c].id, issued_at=now)
        for r, c in zip(row_ind, col_ind)
        if cost[r, c] < BIG
    ]
    return sorted(assignments, key=lambda a: a.order_id)

