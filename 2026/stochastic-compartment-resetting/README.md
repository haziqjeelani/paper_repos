# Stationary Occupancy, Contact Memory, and Epidemic Onset Under Stochastic Resetting on Networks

Code and verified numerical summaries accompanying the *Physical Review E* Regular Article:

> **Stationary occupancy, contact memory, and epidemic onset under stochastic resetting on networks**  
> Haziq Jeelani, Claremont Graduate University

## Contents

- `spatial_theory.py`, `run_theory.py` — Spatial Erlang next-generation closure, Jacobian checks, and exact pair transmission solver.
- `contact_moments.py` — Spectral and phase-reward contact second-moment verification.
- `exact_epidemic.py` — Exact continuous-time event-driven epidemic simulator with Fenwick-tree pair hazard sampling and exact gamma disease clocks.
- `theory.csv` — Spatial closure thresholds across regular and heterogeneous networks.
- `validation_summary.csv`, `validation_contrasts.csv` — Six targeted continuous-time validation contrasts (256 runs/cell).
- `robustness_summary.csv`, `robustness_contrasts.csv` — Twenty pre-specified ten-network replication contrasts (128 runs/cell).
- `shadow_summary.csv`, `mechanism_bridge.csv` — Infection-free shadow contact traces and sole-source vs. full-epidemic seed-offspring bridge.

## External Data

The hospital proximity network (`LH10`) is publicly available from the SocioPatterns Collaboration (http://www.sociopatterns.org/datasets/).
