# Equal Structural Entropy, Different Epidemic Outcomes

Reproduction code, exact rational verifiers, and verified summary datasets for:

**Equal Structural Entropy, Different Epidemic Outcomes: A Quantitative Counterexample and Controlled Edge-Removal Study**  
Haziq Jeelani, Center for Information Systems and Technology, Claremont Graduate University (`haziq.jeelani@cgu.edu`)

## Repository Contents

- `src/controlled_mechanism.py`: Two-clique analytical counterexample ($G_m$), exact 8-node Markov recursion, batched and edge-wise SIR simulators, and 16,384-trial confirmatory Hoeffding test (`results/controlled_mechanism/gate2_summary.json`, `fixed_sensitivities.csv`).
- `regime_followup/verify_witness.py`: Two independent exact rational verifiers (edge-subset enumeration and connected-subset recursion) for the 17-vertex, four-regular bridgeless regime-reversal witness $W_{17}$ (`regime_followup/witness_results.json`).
- `regime_followup/check_sparse.py`: 12-graph sparse follow-up under 32,768 paired bond-percolation draws (`regime_followup/sparse_results.json`).
- `src/full_comparison.py`, `src/se_maximizer.py`, `src/intervention_baselines.py`, `src/epidemic_sim.py`, `src/analysis.py`: Controlled empirical comparison across nine unweighted contact networks, three connectivity-preserving budgets (5%, 10%, 20%), and three transmissibility regimes (`results/full_comparison_results.csv`, `results/network_summary.csv`, `results/network_contrasts.csv`, `results/gate1_summary.json`).
- `src/adaptive_and_resistance_controls.py`, `src/graph_kernels.c`: Matched adaptive controls (adaptive degree-product, greedy 2D structural resistance $R = H^1 - H^2$, adaptive community-bridge, and adaptive Brandes edge betweenness) across all nine networks, three budgets, and three regimes (`results/adaptive_resistance_controls.csv`, `results/adaptive_resistance_summary.json`).
- `src/learned_edge_baseline.py`, `src/random_order_sensitivity.py`, `src/regime_replication.py`: Leave-one-network-out GBM edge scorer, 10-order random sensitivity, and deep-regime adaptive betweenness controls.

## Quick Verification

```bash
# Verify exact 17-vertex regime-reversal witness (rational arithmetic)
python3 regime_followup/verify_witness.py

# Verify two-clique finite-size bound and 8-node exact checks
python3 src/controlled_mechanism.py

# Re-verify summary contracts from saved results
python3 src/verify_repair_contracts.py
```

## Benchmark Datasets

All nine empirical contact networks (Zachary Karate Club, Doubtful Sound Dolphins, EmailEUCore, and six SocioPatterns networks: LH10, InVS13, InVS15, LyonSchool, Thiers13, SFHH) are publicly available from their original repositories cited in Section 2 of the manuscript.
