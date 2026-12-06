# GNN-Enhanced Deep Reinforcement Learning for Network Traffic Engineering

This repository studies how graph-based reinforcement learning decides
**where to forward traffic** and **where to place services**.
It contains two Python simulators, heuristic baselines, trainable policies, and
a reproducible benchmark for service placement under node failures.

| Research track | Decision | Models and baselines |
| --- | --- | --- |
| [V1 · Traffic routing](gnn_rl_network/README.md) | Choose the next hop for a flow in a network with competing traffic and congestion. | Shortest path, random routing, and PPO with GCN, GAT, or GraphSAGE embeddings. |
| [V2 · Cloud–edge service placement](cloud_edge_marl/README.md) | Place, wait, or reject a request subject to CPU, RAM, bandwidth, and latency constraints. | Random and Greedy, centralized maskable PPO, IPPO, shared-actor MAPPO, and GNN-assisted IPPO. |

[Quick start](#quick-start) · [Benchmark results](#benchmark-results) · [Reproduce the benchmark](#reproduce-the-benchmark) · [Dashboard](#dashboard)

## Benchmark results

The V2 benchmark compares five methods on **7-, 13-, and 25-node networks**.
Each learned method was trained from scratch with three seeds and 8,192
aggregate decisions per run. Evaluation used eight held-out 64-request streams
per policy and condition, for **624 test episodes** across two failure conditions.

**Greedy earned the highest mean return on all three networks without failures.**
At a node failure probability of 0.1 per simulator tick, IPPO had the highest
mean return on 7 nodes and GCN-IPPO had the highest mean on 13 and 25 nodes.

| Nodes | Greedy | PPO | IPPO | MAPPO | GCN-IPPO |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 38.45 | 38.39 ± 4.48 | **43.87 ± 0.54** | 38.01 ± 2.04 | 39.06 ± 4.22 |
| 13 | 42.53 | 46.77 ± 0.47 | 50.77 ± 0.43 | 43.39 ± 8.94 | **52.27 ± 1.91** |
| 25 | 45.29 | 49.49 ± 2.39 | 51.81 ± 2.95 | 44.10 ± 9.24 | **52.99 ± 2.62** |

Mean episode return at failure probability 0.1, with sample standard deviation
across training seeds for learned policies. Higher return is better. Greedy is
a fixed policy, so its values are averages over the same held-out streams.

![Seven-node benchmark comparing the test return of Greedy, PPO, IPPO, MAPPO and GCN-IPPO with and without node failures.](cloud_edge_marl/research/comparison.png)

The learning curves leave convergence unresolved at this budget. The mask audit
shows that a hidden host can change an actor's available actions through the
global feasibility mask even when its observation stays identical. The
scalability experiment holds the workload fixed across graph sizes, and the
communication analysis estimates payload costs for a deployment model.

[Full report](cloud_edge_marl/research/README.md) · [Results tables](cloud_edge_marl/research/tables.md) · [Learning curves](cloud_edge_marl/research/learning_curves.pdf) · [Scalability figure](cloud_edge_marl/research/scalability.pdf) · [System model](cloud_edge_marl/research/system_model.md) · [Raw data](cloud_edge_marl/research/results.json)

## Quick start

Run the commands from the repository root. The published benchmark used
Python 3.14.3. The V2 requirements file includes the dependencies for both tracks.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies, then evaluate a seeded cloud–edge workload.

```console
python -m pip install -r cloud_edge_marl/requirements.txt
python -m cloud_edge_marl.evaluate --requests 64 --seed 2000 --failure-probability 0.1
```

On a fresh checkout, this runs Random and Greedy. The evaluator also runs
compatible saved policies it finds. It prints metrics such as acceptance rate,
p95 placement latency, and dropped services, and saves the results to
`cloud_edge_marl/artifacts/evaluation_results.json`.

Run the V1 routing evaluation with the same command-line setup.

```console
python gnn_rl_network/evaluate.py --seed 0
```

V1 evaluates shortest-path and random routing on the same traffic flows. It
includes the learned PPO policy when a compatible checkpoint is available.
See the [V1 guide](gnn_rl_network/README.md) for encoder pretraining and the
[V2 guide](cloud_edge_marl/README.md) for individual policy training.

## Reproduce the benchmark

Train fresh V2 policies and generate figures and tables in a separate output
directory.

```console
python -m cloud_edge_marl.research_benchmark --output cloud_edge_marl/artifacts/replication/results.json
python -m cloud_edge_marl.research_figures cloud_edge_marl/artifacts/replication/results.json
```

The output includes per-episode metrics, training checkpoints, seed lists, and
dependency versions. The [experiment protocol](cloud_edge_marl/research/README.md#experimental-design)
describes the training budget, topology construction, and limits on interpreting
the results.

## Dashboard

The dashboard replays V2 placement decisions and shows how resource use and
request outcomes evolve. Open the included replay data by serving the static
files and visiting `http://127.0.0.1:8765/`.

```console
python -m http.server 8765 --directory dashboard/dist
```

The [dashboard guide](dashboard/README.md) shows how to export a new replay.

## Tests

```console
python -m unittest discover -s gnn_rl_network/tests -v
python -m unittest discover -s cloud_edge_marl/tests -v
```
