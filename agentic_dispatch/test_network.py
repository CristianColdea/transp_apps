from __future__ import annotations

import networkx as nx

from dispatch import build_network

G = build_network("Antwerp, Belgium", "data/antwerp_drive.graphml")

print(f"nodes: {G.number_of_nodes()}, edges: {G.number_of_edges()}")
print(f"strongly connected: {nx.is_strongly_connected(G)}")
print(f"max speed_kph: {max(d['speed_kph'] for _, _, d in G.edges(data=True))}")
print(f"every edge has travel_time: {all('travel_time' in d for _, _, d in G.edges(data=True))}")
