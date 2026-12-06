# Benchmark tables

Cells report mean ± sample standard deviation across training seeds after averaging the
8 held-out episodes per failure condition within each seed. Greedy has one fixed
policy, so its reported value is the mean across the same test streams.
Latency is the mean of per-episode p95 values for accepted requests. Reward differences
pair each trained policy with Greedy on the same test workload seeds.

## 7 nodes

| Failure probability | Method | Return | Δ return vs Greedy | Accepted (%) | p95 latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | Greedy | 99.65 | — | 96.48 | 14.07 |
| 0 | PPO | 89.29 ± 0.16 | -10.35 ± 0.16 | 97.66 ± 1.79 | 14.65 ± 0.60 |
| 0 | IPPO | 95.94 ± 3.05 | -3.70 ± 3.05 | 98.11 ± 0.49 | 14.56 ± 0.19 |
| 0 | MAPPO | 85.02 ± 7.02 | -14.63 ± 7.02 | 94.66 ± 4.02 | 13.89 ± 1.59 |
| 0 | GCN-IPPO | 95.94 ± 1.00 | -3.70 ± 1.00 | 98.11 ± 0.98 | 14.85 ± 0.08 |
| 0.1 | Greedy | 38.45 | — | 58.59 | 10.38 |
| 0.1 | PPO | 38.39 ± 4.48 | -0.06 ± 4.48 | 63.09 ± 4.06 | 12.76 ± 1.69 |
| 0.1 | IPPO | 43.87 ± 0.54 | 5.43 ± 0.54 | 64.71 ± 0.74 | 13.80 ± 0.31 |
| 0.1 | MAPPO | 38.01 ± 2.04 | -0.44 ± 2.04 | 62.76 ± 2.28 | 12.22 ± 3.53 |
| 0.1 | GCN-IPPO | 39.06 ± 4.22 | 0.61 ± 4.22 | 61.98 ± 2.83 | 13.95 ± 0.55 |

## 13 nodes

| Failure probability | Method | Return | Δ return vs Greedy | Accepted (%) | p95 latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | Greedy | 108.67 | — | 99.02 | 10.30 |
| 0 | PPO | 89.74 ± 1.36 | -18.93 ± 1.36 | 99.22 ± 0.68 | 17.89 ± 2.64 |
| 0 | IPPO | 98.04 ± 2.03 | -10.63 ± 2.03 | 98.18 ± 1.30 | 14.04 ± 0.46 |
| 0 | MAPPO | 89.49 ± 1.18 | -19.18 ± 1.18 | 98.50 ± 0.49 | 19.24 ± 0.84 |
| 0 | GCN-IPPO | 101.73 ± 0.62 | -6.94 ± 0.62 | 99.22 ± 0.34 | 13.53 ± 0.80 |
| 0.1 | Greedy | 42.53 | — | 60.55 | 7.78 |
| 0.1 | PPO | 46.77 ± 0.47 | 4.25 ± 0.47 | 70.05 ± 0.49 | 16.68 ± 2.12 |
| 0.1 | IPPO | 50.77 ± 0.43 | 8.24 ± 0.43 | 68.75 ± 0.39 | 12.97 ± 1.52 |
| 0.1 | MAPPO | 43.39 ± 8.94 | 0.86 ± 8.94 | 67.45 ± 5.83 | 17.64 ± 0.29 |
| 0.1 | GCN-IPPO | 52.27 ± 1.91 | 9.74 ± 1.91 | 68.75 ± 1.56 | 10.69 ± 3.21 |

## 25 nodes

| Failure probability | Method | Return | Δ return vs Greedy | Accepted (%) | p95 latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | Greedy | 111.73 | — | 99.80 | 7.45 |
| 0 | PPO | 90.19 ± 2.65 | -21.53 ± 2.65 | 99.93 ± 0.11 | 19.12 ± 4.04 |
| 0 | IPPO | 98.80 ± 1.79 | -12.93 ± 1.79 | 99.22 ± 1.03 | 15.59 ± 0.67 |
| 0 | MAPPO | 89.79 ± 0.69 | -21.94 ± 0.69 | 100.00 ± 0.00 | 16.29 ± 3.28 |
| 0 | GCN-IPPO | 102.07 ± 3.10 | -9.66 ± 3.10 | 99.22 ± 0.68 | 14.29 ± 1.51 |
| 0.1 | Greedy | 45.29 | — | 61.52 | 5.43 |
| 0.1 | PPO | 49.49 ± 2.39 | 4.20 ± 2.39 | 71.61 ± 0.41 | 18.73 ± 3.98 |
| 0.1 | IPPO | 51.81 ± 2.95 | 6.52 ± 2.95 | 69.53 ± 1.35 | 13.43 ± 1.17 |
| 0.1 | MAPPO | 44.10 ± 9.24 | -1.19 ± 9.24 | 68.16 ± 5.76 | 15.05 ± 1.57 |
| 0.1 | GCN-IPPO | 52.99 ± 2.62 | 7.70 ± 2.62 | 69.21 ± 0.88 | 11.56 ± 1.34 |

## Learning stability at failure probability 0.1

Start and end use the same validation seeds. Final-step change is end minus the
preceding checkpoint. End below peak counts training runs that finished below an
earlier sampled checkpoint. Checkpoints are too sparse to establish convergence.

| Nodes | Method | Untrained | Final | Final-step change | End below peak |
| ---: | --- | ---: | ---: | ---: | ---: |
| 7 | PPO | -6.77 ± 26.00 | 39.01 ± 7.43 | -3.02 ± 6.68 | 2/3 |
| 7 | IPPO | -4.04 ± 8.94 | 40.14 ± 5.17 | -4.32 ± 5.36 | 3/3 |
| 7 | MAPPO | -1.40 ± 35.99 | 36.55 ± 7.72 | -3.96 ± 8.79 | 2/3 |
| 7 | GCN-IPPO | -9.29 ± 7.07 | 44.52 ± 3.68 | -3.68 ± 2.97 | 3/3 |
| 13 | PPO | -13.92 ± 38.90 | 42.94 ± 1.89 | -0.94 ± 1.32 | 3/3 |
| 13 | IPPO | -13.35 ± 5.55 | 49.45 ± 1.83 | -0.22 ± 2.43 | 1/3 |
| 13 | MAPPO | -1.97 ± 17.80 | 42.68 ± 6.74 | -4.75 ± 6.93 | 3/3 |
| 13 | GCN-IPPO | -9.51 ± 4.80 | 49.32 ± 2.77 | 1.28 ± 4.95 | 1/3 |
| 25 | PPO | -11.50 ± 41.74 | 49.86 ± 0.57 | 0.48 ± 2.84 | 2/3 |
| 25 | IPPO | 8.86 ± 9.32 | 52.64 ± 3.45 | 3.60 ± 3.38 | 0/3 |
| 25 | MAPPO | 18.65 ± 10.34 | 43.85 ± 10.79 | 1.12 ± 1.53 | 2/3 |
| 25 | GCN-IPPO | 2.67 ± 3.53 | 55.03 ± 1.78 | 2.29 ± 4.63 | 1/3 |

## Runtime at failure probability 0.1

| Nodes | Method | Median evaluation ms/decision | Median training seconds |
| ---: | --- | ---: | ---: |
| 7 | Greedy | 0.212 | — |
| 7 | PPO | 0.638 | 9.28 |
| 7 | IPPO | 1.292 | 16.66 |
| 7 | MAPPO | 0.558 | 7.59 |
| 7 | GCN-IPPO | 1.307 | 17.26 |
| 13 | Greedy | 0.381 | — |
| 13 | PPO | 0.775 | 10.35 |
| 13 | IPPO | 0.935 | 11.73 |
| 13 | MAPPO | 0.719 | 8.53 |
| 13 | GCN-IPPO | 1.447 | 18.93 |
| 25 | Greedy | 0.841 | — |
| 25 | PPO | 1.120 | 13.36 |
| 25 | IPPO | 1.331 | 15.50 |
| 25 | MAPPO | 1.073 | 11.87 |
| 25 | GCN-IPPO | 1.768 | 23.26 |

## Modeled telemetry cost

| Nodes | Sources | Snapshots per decision | Packet-hops per decision | Byte-hops per decision | Byte-hops for a refresh at every source | Packed oracle reply bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 4 | 4 | 14 | 280 | 1120 | 2 |
| 13 | 8 | 4 | 14 | 280 | 2240 | 2 |
| 25 | 16 | 4 | 14 | 280 | 4480 | 4 |
