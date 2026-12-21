"""
Two small experiments, not one bigger run.
1. A scarcity sweep (the policy-quality question). Same orders and jams;
N_VEHICLES = 10, 15, 20, 25, 30, 40, 50; both policies.
That gives one table or chart showing where the dispatcher's advantage
appears as vehicles become scarce. This is the central result for Section 6.5.
    1.2. A trap: mean_time_in_system_min counts completed orders only.
    If a scarce run hits the drain cap and the two policies leave different
    numbers of orders unserved, their means aren't comparable. Always report
    unserved_orders next to the mean, and treat any run with unserved orders
    separately.
2. A scale test (the computation question). The decomposition's
"200–300 vehicles" is about whether the dispatcher stays fast, not about
quality. Scale orders with the fleet, e.g. 250 vehicles and 1,500 orders,
and look at max_cycle_ms. Expect it to grow a lot, since Component 6 checks
every vehicle–order pair in Python.
"""
