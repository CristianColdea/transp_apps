from dispatch import generate_orders, make_fleet

import numpy as np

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

# make_fleet section
a1 = make_fleet(5, 0, [1.2, 3.5, 7.0, 24.0], 44)
b1 = make_fleet(5, 0, [1.2, 3.5, 7.0, 24.0], 44)
print([v.capacity for v in a1], a1 == b1)
