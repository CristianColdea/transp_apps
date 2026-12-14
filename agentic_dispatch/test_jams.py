import networkx as nx

from dispatch import generate_jams

G = nx.MultiDiGraph()
coords = {101: (51.21, 4.40), 102: (51.23, 4.42), 103: (51.26, 4.36)}  # (lat, lon)
for n, (lat, lon) in coords.items():
    G.add_node(n, y=lat, x=lon)
G.add_node(100, y=51.26, x=4.358)            # base, not a candidate

args = dict(G=G, candidate_nodes=[101, 102, 103], n_jams=50,
            horizon=28800.0, seed=45)
a = generate_jams(**args)
b = generate_jams(**args)

print(a == b)                                                       # same seed, same jams
print([j.id for j in a] == list(range(50)))                         # ids 0..49
print(all(a[i].start <= a[i + 1].start for i in range(49)))         # sorted by start
print(all(j.centroid in coords.values() for j in a))                # (lat, lon) of a candidate
print(all(500 <= j.radius_m <= 2000 for j in a))                    # radius range
print(all(0.3 <= j.speed_factor <= 0.7 for j in a))                 # factor range
print(all(0 <= j.start < 28800 for j in a))                         # start in [0, horizon)
print(all(1800 <= j.end - j.start <= 7200 for j in a))              # duration range
