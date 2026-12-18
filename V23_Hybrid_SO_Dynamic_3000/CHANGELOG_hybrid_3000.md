# V23 Hybrid 3000 — Change log

- SO: `simulate_dynamic_scheduler()` **only**, no DP, full 3000 iterations per scheduling epoch.
- GA: `simulate_single_batch()`, full 3000 generations per offline FIFO window.
- Greedy: unchanged offline fastest-capable-node policy; no optimizer iterations.
- Formal populations: SO=40, GA=8 (GA elite=2).
- Dynamic SO `QoS_T` uses the same Eq9 operationalized `time_quality` function as offline, without obsolete `time_quality_max_s=14`.
- SO dynamic convergence streamed into an online epoch-average (O(iterations) memory); GA offline averages real per-window convergence.
- Per-run convergence is written atomically to `convergence/*.json.gz` with 3001 points and first/last/mean curves.
- Generate individual iteration-convergence PNGs per method / N / Q, and English-only performance PNGs.
- Added engine/iteration diagnostics and code-hash manifest to isolate results; resumable only when record + convergence file match.
- Updated tests; no V24/V25 modifications.

## Q13 revision (2026-12-17)

- Replaced default `q_cases` with 13 values: 250, 500, 750, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000.
- Retained SO dynamic / GA and Greedy offline, 3000 optimizer iterations, per-run nested seeds, and English charts.
- Changed default result directory to `results_formal_hybrid_SO_dynamic_3000_Q13` to avoid mixing different Q grids.
