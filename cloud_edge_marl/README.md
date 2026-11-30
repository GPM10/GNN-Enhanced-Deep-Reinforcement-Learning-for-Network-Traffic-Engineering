# V2: Cloud-Edge Service Orchestration

This package extends V1 from next-hop traffic routing to resource-constrained
service placement across a cloud-edge continuum.

Install the V2 dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -r cloud_edge_marl\requirements.txt
```

## Current milestone

- Heterogeneous far-edge, edge, and cloud compute nodes
- CPU, RAM, and link-bandwidth reservations
- Congestion-sensitive path latency and service latency SLAs
- Services with different resource profiles and finite durations
- Placement, wait, and reject actions
- Random and resource-aware greedy baselines
- Gymnasium-compatible centralized environment
- Mask-aware centralized PPO
- Placement distribution, p50/p95 latency, SLA margin, and resource-utilization metrics

Run the baseline comparison from the repository root:

```powershell
.venv\Scripts\python.exe -m cloud_edge_marl.evaluate --requests 100 --seed 0
```

Run the tests:

```powershell
.venv\Scripts\python.exe -m unittest discover -s cloud_edge_marl/tests -v
```

Train and evaluate centralized PPO:

```powershell
.venv\Scripts\python.exe -m cloud_edge_marl.train_ppo --timesteps 100000 --seed 0
.venv\Scripts\python.exe -m cloud_edge_marl.evaluate --requests 100 --seed 0
```

The PPO policy uses action masks, so it cannot select hosts that violate current
CPU, RAM, bandwidth, availability, or latency constraints. The next milestone
adds node failures and recovery, followed by local multi-agent observations and
independent PPO.

Accepted placements receive `2 - latency/max_latency`; rejection, waiting, and
invalid actions use proportionally scaled penalties. Models trained with the
earlier reward definition should be retrained from scratch. Observations include
episode progress and current-request wait state so the finite-horizon value
function remains Markovian.
