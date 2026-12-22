from __future__ import annotations

import heapq
import logging
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, NamedTuple

import folium
import networkx as nx
import numpy as np
import numpy.typing as npt
import osmnx as ox
import pandas as pd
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

PLACE: str = "Antwerp, Belgium"
GRAPHML_PATH: str = "data/antwerp_drive.graphml"
DEPOT: tuple[float, float] = (51.2600, 4.3580)  # (lat, lon)
N_CANDIDATES: int = 200
N_ORDERS: int = 300
MIN_TONNAGE: float = 0.2
N_JAMS: int = 3
N_VEHICLES: int = 50
CAPACITIES: list[float] = [1.2, 3.5, 7.0, 24.0]  # tonnes of payload

logger = logging.getLogger(__name__)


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
        otherwise and the trip alone fits within DRIVE_LIMIT, so a 
        full rest would make it feasible..
    """
    idle, fits, in_time = _feasibility_conditions(vehicle, order, tt, index)
    trip = tt[index[vehicle.node], index[order.load_node]] + tt[
        index[order.load_node], index[order.dest_node]
    ]
    fits_after_rest = bool(trip <= DRIVE_LIMIT)
    return idle and fits and not in_time and fits_after_rest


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


def apply_assignment(
    state: FleetState,
    a: Assignment,
    tt: npt.NDArray[np.float64],
    index: dict[int, int],
    now: float,
) -> float:
    """Apply one assignment to the state and return when the vehicle is free.

    The vehicle drives to the loading node, is loaded and unloaded
    (SERVICE_TIME, busy but not driving) and ends at the delivery node. The
    order moves from pending to in_progress. Writes an 'assignment_issued'
    log record.

    Args:
        state: The shared fleet state, modified in place.
        a: The assignment to apply.
        tt: Travel-time matrix in seconds (Component 3).
        index: Mapping from OSM node id to position in tt.
        now: Current simulation time.

    Returns:
        The time at which the vehicle becomes free; the event loop schedules
        VEHICLE_FREE at this time.
    """
    vehicle = state.vehicles[a.vehicle_id]
    order = state.orders[a.order_id]
    # Read both legs before vehicle.node changes; float() avoids NumPy scalars.
    t_to_load = float(tt[index[vehicle.node], index[order.load_node]])
    t_load_to_dest = float(tt[index[order.load_node], index[order.dest_node]])

    vehicle.status = "en_route"
    vehicle.node = order.dest_node
    vehicle.drive_time += t_to_load + t_load_to_dest
    vehicle.busy_time += t_to_load + SERVICE_TIME + t_load_to_dest
    vehicle.free_at = now + t_to_load + SERVICE_TIME + t_load_to_dest

    state.pending.remove(order.id)
    state.in_progress.add(order.id)

    state.log.append(
        (
            now,
            "assignment_issued",
            {
                "vehicle_id": vehicle.id,
                "order_id": order.id,
                "t_to_load": t_to_load,
                "t_load_to_dest": t_load_to_dest,
                "free_at": vehicle.free_at,
            },
        )
    )
    return vehicle.free_at


def on_vehicle_free(
    state: FleetState, vehicle_id: int, order_id: int, now: float
) -> float | None:
    """Complete the vehicle's order; start a break if the driving limit is reached.

    Moves the order from in_progress to completed and writes a 'vehicle_free'
    log record. If the vehicle's drive_time is at least DRIVE_LIMIT, it calls
    start_break, which writes 'break_started'; otherwise the vehicle becomes
    idle.

    Args:
        state: The shared fleet state, modified in place.
        vehicle_id: The vehicle that has just delivered.
        order_id: The order it delivered.
        now: Current simulation time (the delivery time).

    Returns:
        The break end time if a break was started, so the event loop can
        schedule BREAK_END; None otherwise.
    """
    state.in_progress.remove(order_id)
    state.completed[order_id] = now
    state.log.append(
        (now, "vehicle_free", {"vehicle_id": vehicle_id, "order_id": order_id})
    )

    vehicle = state.vehicles[vehicle_id]
    if vehicle.drive_time >= DRIVE_LIMIT:
        return start_break(state, vehicle_id, now)
    vehicle.status = "idle"
    return None


def start_break(state: FleetState, vehicle_id: int, now: float) -> float:
    """Put the vehicle on its mandatory break.

    Sets status to 'on_break' and free_at to now + BREAK_DURATION, and writes
    a 'break_started' log record. Called from on_vehicle_free and from the
    break rule in the event loop.

    Args:
        state: The shared fleet state, modified in place.
        vehicle_id: The vehicle that starts its break.
        now: Current simulation time.

    Returns:
        The break end time; the event loop schedules BREAK_END at this time.
    """
    vehicle = state.vehicles[vehicle_id]
    vehicle.status = "on_break"
    vehicle.free_at = now + BREAK_DURATION
    state.log.append(
        (now, "break_started", {"vehicle_id": vehicle_id, "until": vehicle.free_at})
    )
    return vehicle.free_at


def on_break_end(state: FleetState, vehicle_id: int, now: float) -> None:
    """End the vehicle's break: reset its driving time and make it idle.

    Writes a 'break_ended' log record.

    Args:
        state: The shared fleet state, modified in place.
        vehicle_id: The vehicle whose break ends.
        now: Current simulation time.
    """
    vehicle = state.vehicles[vehicle_id]
    vehicle.drive_time = 0.0
    vehicle.status = "idle"
    state.log.append((now, "break_ended", {"vehicle_id": vehicle_id}))


def escalate_waiting(state: FleetState, now: float) -> None:
    """Log every pending order that has waited longer than ESCALATION_WAIT.

    The strategic tier reduced to logging. Pending orders are processed in
    id order, so the log is deterministic. An order is escalated when
    now - arrival > ESCALATION_WAIT (strictly), and at most once: its id is
    added to state.escalated. Writes one 'escalation' record per escalated
    order.

    Args:
        state: The shared fleet state, modified in place.
        now: Current simulation time.
    """
    for order_id in sorted(state.pending):
        if order_id in state.escalated:
            continue
        waited = now - state.orders[order_id].arrival
        if waited > ESCALATION_WAIT:
            state.log.append(
                (now, "escalation", {"order_id": order_id, "waited": waited})
            )
            state.escalated.add(order_id)


def on_order_arrival(state: FleetState, order: Order, now: float) -> None:
    """Register a newly arrived order as pending.

    Adds the order to state.orders and its id to state.pending, and writes an
    'order_arrived' log record.

    Args:
        state: The shared fleet state, modified in place.
        order: The order that has arrived.
        now: Current simulation time.
    """
    state.orders[order.id] = order
    state.pending.add(order.id)
    state.log.append((now, "order_arrived", {"order_id": order.id}))


def on_jam_start(state: FleetState, jam: Jam, now: float) -> None:
    """Register a jam as active.

    Adds the jam to state.active_jams and writes a 'jam_started' log record.
    The travel-time matrix is not part of the state; the event loop rebuilds
    it.

    Args:
        state: The shared fleet state, modified in place.
        jam: The jam that starts.
        now: Current simulation time.
    """
    state.active_jams[jam.id] = jam
    state.log.append((now, "jam_started", {"jam_id": jam.id}))


def on_jam_end(state: FleetState, jam_id: int, now: float) -> None:
    """Remove a jam from the active set.

    Removes the jam from state.active_jams and writes a 'jam_ended' log
    record.

    Args:
        state: The shared fleet state, modified in place.
        jam_id: The id of the jam that ends.
        now: Current simulation time.
    """
    del state.active_jams[jam_id]
    state.log.append((now, "jam_ended", {"jam_id": jam_id}))


def run_simulation(
    state: FleetState,
    orders: list[Order],
    jams: list[Jam],
    policy: Policy,
    G: nx.MultiDiGraph[int],
    tt0: npt.NDArray[np.float64],
    index: dict[int, int],
    key_nodes: list[int],
    horizon: float,
) -> FleetState:
    """Run the discrete-event simulation with the given dispatch policy.

    Events wait in a priority queue as (time, priority, seq, kind, payload);
    at equal times the priority puts state changes (jams 0, vehicle free and
    break end 1, order arrival 2) before the dispatch tick (3), and seq keeps
    the order deterministic. The state changes only through the Component 7
    functions; this loop itself writes only state.cycle_times and
    state.end_time. On every jam start or end, the travel-time matrix is
    rebuilt from G and the active jams, or reset to tt0 when none is active.

    A dispatch tick: (1) call the policy, timing only that call; (2) apply
    its assignments and schedule VEHICLE_FREE; (3) break rule: in id order,
    an idle vehicle for which no pending order is feasible, but at least one
    fails only on drive time, starts its break; (4) escalate long waits;
    (5) schedule the next tick if orders can still arrive or are pending or
    in progress.

    The run stops right after the VEHICLE_FREE that completes the last order
    (normal stop); when the next event lies beyond horizon + DRAIN_LIMIT
    (drain cap, warning, end_time = horizon + DRAIN_LIMIT); after more than
    MAX_EVENTS processed events (safety stop, error); or when the queue is
    empty. Except for the drain cap, end_time is the time of the last
    processed event.

    Args:
        state: A fresh FleetState built from make_fleet's vehicles;
            modified in place.
        orders: All orders of the scenario, sorted by arrival time.
        jams: All jams of the scenario.
        policy: The decision rule, dispatch_policy or baseline_policy.
        G: The original road network; never modified.
        tt0: Jam-free travel-time matrix over key_nodes.
        index: Mapping from OSM node id to position in tt0.
        key_nodes: The base node followed by the candidate nodes.
        horizon: End of the order arrival window (seconds).

    Returns:
        The same state object, after the run.

    Raises:
        RuntimeError: If a rebuilt matrix has a different index from tt0.
        ValueError: If an event of unknown kind is found in the queue.
    """
    priority = {
        "JAM_START": 0,
        "JAM_END": 0,
        "VEHICLE_FREE": 1,
        "BREAK_END": 1,
        "ORDER_ARRIVAL": 2,
        "DISPATCH_TICK": 3,
    }
    # Payload: jam id, (vehicle id, order id), vehicle id, order id or None.
    queue: list[tuple[float, int, int, str, Any]] = []
    seq = 0

    def push(t: float, kind: str, payload: Any) -> None:
        nonlocal seq
        heapq.heappush(queue, (float(t), priority[kind], seq, kind, payload))
        seq += 1

    def current_matrix() -> npt.NDArray[np.float64]:
        if not state.active_jams:
            return tt0
        new_tt, new_index = build_travel_time_matrix(
            jammed_graph(G, state.active_jams), key_nodes
        )
        if new_index != index:
            msg = "rebuilt travel-time matrix has a different index from tt0"
            raise RuntimeError(msg)
        return new_tt

    orders_by_id = {order.id: order for order in orders}
    jams_by_id = {jam.id: jam for jam in jams}
    for order in orders:
        push(order.arrival, "ORDER_ARRIVAL", order.id)
    for jam in jams:
        push(jam.start, "JAM_START", jam.id)
        push(jam.end, "JAM_END", jam.id)
    push(0.0, "DISPATCH_TICK", None)

    tt = tt0
    drain_cap = horizon + DRAIN_LIMIT
    now = 0.0
    processed = 0
    while queue:
        if queue[0][0] > drain_cap:
            logger.warning(
                "Drain cap reached: next event at %.1f s is beyond %.1f s; "
                "%d orders unserved",
                queue[0][0],
                drain_cap,
                len(state.orders) - len(state.completed),
            )
            state.end_time = drain_cap
            return state

        now, _, _, kind, payload = heapq.heappop(queue)
        processed += 1

        if kind == "JAM_START":
            on_jam_start(state, jams_by_id[payload], now)
            tt = current_matrix()
        elif kind == "JAM_END":
            on_jam_end(state, payload, now)
            tt = current_matrix()
        elif kind == "VEHICLE_FREE":
            vehicle_id, order_id = payload
            break_end = on_vehicle_free(state, vehicle_id, order_id, now)
            if break_end is not None:
                push(break_end, "BREAK_END", vehicle_id)
            if len(state.completed) == len(orders):
                break  # normal stop: the last order has been delivered
        elif kind == "BREAK_END":
            on_break_end(state, payload, now)
        elif kind == "ORDER_ARRIVAL":
            on_order_arrival(state, orders_by_id[payload], now)
        elif kind == "DISPATCH_TICK":
            # Step 1: run the policy; only this call is timed.
            start = time.perf_counter()
            assignments = policy(state, now, tt, index)
            state.cycle_times.append((time.perf_counter() - start) * 1000.0)
            # Step 2: apply the assignments.
            for a in assignments:
                free_at = apply_assignment(state, a, tt, index, now)
                push(free_at, "VEHICLE_FREE", (a.vehicle_id, a.order_id))
            # Step 3: break rule, idle vehicles in id order.
            pending = [state.orders[oid] for oid in sorted(state.pending)]
            for vehicle_id in sorted(state.vehicles):
                vehicle = state.vehicles[vehicle_id]
                if vehicle.status != "idle":
                    continue
                if any(is_feasible(vehicle, o, tt, index) for o in pending):
                    continue
                if any(
                    fails_only_on_drive_time(vehicle, o, tt, index) for o in pending
                ):
                    break_end = start_break(state, vehicle_id, now)
                    push(break_end, "BREAK_END", vehicle_id)
            # Step 4: escalation.
            escalate_waiting(state, now)
            # Step 5: next tick only while there is or will be work.
            if now < horizon or state.pending or state.in_progress:
                push(now + TICK, "DISPATCH_TICK", None)
        else:
            raise ValueError(f"unknown event kind: {kind}")

        if processed > MAX_EVENTS:
            logger.error("Safety stop after %d events at %.1f s", processed, now)
            break

    state.end_time = now
    return state


def baseline_policy(
    state: FleetState,
    now: float,
    tt: npt.NDArray[np.float64],
    index: dict[int, int],
) -> list[Assignment]:
    """Greedy baseline: each order, in id order, takes the nearest feasible vehicle.

    The rule a human dispatcher would apply. Pending orders are taken in id
    (= arrival) order; each takes, among the idle vehicles not yet used in
    this tick that pass is_feasible, the one with the smallest dispatcher 
    cost: travel time to the loading node plus the same EPS_CAP and EPS_ID
    terms as dispatch_policy. Same signature as dispatch_policy, so
    it fits Policy. The state is only read, never modified.

    Args:
        state: The shared fleet state.
        now: Current simulation time, stored as issued_at.
        tt: Travel-time matrix in seconds (Component 3).
        index: Mapping from OSM node id to position in tt.

    Returns:
        One Assignment per served order, sorted by order_id; an empty list if
        no order can be served.
    """
    idle = sorted(
        (v for v in state.vehicles.values() if v.status == "idle"),
        key=lambda v: v.id,
    )
    used: set[int] = set()
    assignments: list[Assignment] = []
    for order_id in sorted(state.pending):
        order = state.orders[order_id]
        options = [
            v for v in idle if v.id not in used and is_feasible(v, order, tt, index)
        ]
        if not options:
            continue
        best = min(
            options,
            key=lambda v: float(tt[index[v.node], index[order.load_node]])
            + EPS_CAP * v.capacity
            + EPS_ID * v.id,
        )   
        used.add(best.id)
        assignments.append(
            Assignment(vehicle_id=best.id, order_id=order.id, issued_at=now)
        )
    return assignments


def compute_metrics(state: FleetState) -> dict[str, float]:
    """Compute the five performance metrics of a finished run.

    Args:
        state: The fleet state after run_simulation.

    Returns:
        A dict with five float values:
        mean_time_in_system_min (mean of delivery minus arrival time over
        completed orders, minutes; nan if none completed), unserved_orders
        (orders not completed), fleet_utilization_pct (total busy time over
        number of vehicles times end_time, percent; nan if end_time is 0 or
        the fleet is empty), mean_cycle_ms and max_cycle_ms (policy 
        computation time per tick, milliseconds; nan if no tick was run).
    """
    times = [state.completed[i] - state.orders[i].arrival for i in state.completed]
    mean_tis = sum(times) / len(times) / 60.0 if times else math.nan
    unserved = sum(1 for i in state.orders if i not in state.completed)
    busy = sum(
        v.busy_time - max(0.0, v.free_at - state.end_time)
        if v.status == "en_route"
        else v.busy_time
        for v in state.vehicles.values()
    )
    if state.end_time == 0.0 or not state.vehicles:
        utilization = math.nan

    else:
        utilization = busy / (len(state.vehicles) * state.end_time) * 100.0
    cycles = state.cycle_times
    return {
        "mean_time_in_system_min": float(mean_tis),
        "unserved_orders": float(unserved),
        "fleet_utilization_pct": float(utilization),
        "mean_cycle_ms": sum(cycles) / len(cycles) if cycles else math.nan,
        "max_cycle_ms": max(cycles) if cycles else math.nan,
    }


def main() -> None:
    """Build the scenario, run both policies and write the results.

    Builds the network, snaps the depot to the base node, samples the
    candidates, builds the jam-free matrix, generates orders, fleet and jams,
    and runs run_simulation once per policy, each on a fresh state from
    make_fleet with the same seed. Logs a comparison table and writes
    results/metrics.csv (one row per policy), results/run.log and
    results/map.html (base, loading points and delivery points).
    """
    Path("data").mkdir(exist_ok=True)
    results = Path("results")
    results.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(results / "run.log", mode="w", encoding="utf-8"),
        ],
        force=True
    )

    G = build_network(PLACE, GRAPHML_PATH)
    logger.info("Network: %d nodes, %d edges", len(G), G.number_of_edges())
    base_node = int(ox.distance.nearest_nodes(G, X=DEPOT[1], Y=DEPOT[0]))
    candidates = sample_candidates(G, N_CANDIDATES, base_node, SEED)
    key_nodes = [base_node] + candidates
    start = time.perf_counter()
    tt0, index = build_travel_time_matrix(G, key_nodes)
    logger.info(
        "Base node %d; travel-time matrix %s built in %.2f s",
        base_node,
        tt0.shape,
        time.perf_counter() - start,
    )
    horizon = float(HORIZON)
    orders = generate_orders(
        candidates, tt0, index, base_node, N_ORDERS, horizon,
        MIN_TONNAGE, CAPACITIES, SEED + 1,
    )
    jams = generate_jams(G, candidates, N_JAMS, horizon, SEED + 3)

    policies: dict[str, Policy] = {
        "dispatcher": dispatch_policy,
        "baseline": baseline_policy,
    }
    rows: list[dict[str, Any]] = []
    for name, policy in policies.items():
        fleet = make_fleet(N_VEHICLES, base_node, CAPACITIES, SEED + 2)
        state = FleetState(vehicles={v.id: v for v in fleet})
        start = time.perf_counter()
        run_simulation(
            state, orders, jams, policy, G, tt0, index, key_nodes, horizon
        )
        logger.info(
            "Policy %s: simulation took %.2f s", name, time.perf_counter() - start
        )
        rows.append({"policy": name, **compute_metrics(state)})

    metrics = pd.DataFrame(rows).set_index("policy")
    metrics.to_csv(results / "metrics.csv")
    logger.info("Comparison:\n%s", metrics.to_string(float_format="%.2f"))

    base_yx = (float(G.nodes[base_node]["y"]), float(G.nodes[base_node]["x"]))
    fmap = folium.Map(location=base_yx, zoom_start=12)
    for node in sorted({o.load_node for o in orders}):
        folium.CircleMarker(
            location=(float(G.nodes[node]["y"]), float(G.nodes[node]["x"])),
            radius=4, color="blue", fill=True, tooltip=f"Loading point {node}",
        ).add_to(fmap)
    for node in sorted({o.dest_node for o in orders}):
        folium.CircleMarker(
            location=(float(G.nodes[node]["y"]), float(G.nodes[node]["x"])),
            radius=4, color="green", fill=True, tooltip=f"Delivery point {node}",
        ).add_to(fmap)
    folium.Marker(
        location=base_yx, tooltip=f"Base (node {base_node})",
        icon=folium.Icon(color="red"),
    ).add_to(fmap)
    fmap.save(str(results / "map.html"))
    logger.info("Results written to %s", results.resolve())


if __name__ == "__main__":
    main()

