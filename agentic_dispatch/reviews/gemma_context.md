# Context: these already exist in the file; use them, do not redefine:
# class Order(NamedTuple): id: int, arrival: float, load_node:
# int, dest_node: int, tonnage: float
# @dataclass
# class Vehicle: id: int, capacity: float, node: int, status: str,
# free_at: float, drive_time: float, busy_time: float
# class Jam(NamedTuple): id: int, centroid: tuple[float, float],
# radius_m: float, speed_factor: float, start: float, end: float
# DRIVE_LIMIT: int = 16200
# Use, only if needed, rng = random.Random(seed); never the global random or numpy.random.

