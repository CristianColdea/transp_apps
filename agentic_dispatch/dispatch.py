from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import networkx as nx
import numpy as np
import numpy.typing as npt
import osmnx as ox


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

