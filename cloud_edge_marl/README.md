# V2: Cloud-Edge Service Orchestration

This package extends V1 from next-hop traffic routing to resource-constrained
service placement across a cloud-edge continuum.

Install the V2 dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -r cloud_edge_marl\requirements.txt
```

## Implemented research stack

- Heterogeneous far-edge, edge, and cloud compute nodes
- CPU, RAM, and link-bandwidth reservations
- Congestion-sensitive path latency and service latency SLAs
- Services with different resource profiles and finite durations
- Placement, wait, and reject actions
- Random and resource-aware greedy baselines
- Gymnasium-compatible centralized environment
- Mask-aware centralized PPO
- Four decentralized far-edge agents with hop-limited observations
- Independent PPO (IPPO) with separate policies per agent
- GCN, GAT, and GraphSAGE-assisted IPPO policies
- Shared-actor MAPPO with a centralized critic and decentralized execution
- Seeded node failures, recovery, service migration, and dropped-service metrics
- Placement distribution, p50/p95 latency, SLA margin, and resource-utilization metrics
- Multi-seed evaluation with standard deviation, 95% confidence intervals, and
  reward win rate against the greedy baseline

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

The PPO policies use action masks to filter hosts that violate current CPU, RAM,
bandwidth, availability, or latency constraints. See the [research benchmark](research/README.md)
for multi-seed results, convergence and scalability figures, the mask audit,
communication estimates, and the system model.

Accepted placements receive `2 - latency/max_latency`; rejection, waiting, and
invalid actions use proportionally scaled penalties. Models trained with the
earlier reward definition should be retrained from scratch. Observations include
episode progress and current-request wait state so the finite-horizon value
function remains Markovian.

## Train the multi-agent policies

Each IPPO command trains four independent policies, one for each far-edge source.
Use the same failure probability for training and the main resilience experiment.

```powershell
.venv\Scripts\python.exe -m cloud_edge_marl.train_ppo --timesteps 100000 --failure-probability 0.1
.venv\Scripts\python.exe -m cloud_edge_marl.train_ippo --model-type mlp --timesteps 25000 --failure-probability 0.1
.venv\Scripts\python.exe -m cloud_edge_marl.train_ippo --model-type gcn --timesteps 25000 --failure-probability 0.1
.venv\Scripts\python.exe -m cloud_edge_marl.train_ippo --model-type gat --timesteps 25000 --failure-probability 0.1
.venv\Scripts\python.exe -m cloud_edge_marl.train_ippo --model-type graphsage --timesteps 25000 --failure-probability 0.1
```

Train MAPPO with a shared decentralized actor and centralized value function:

```powershell
.venv\Scripts\python.exe -m cloud_edge_marl.train_mappo --timesteps 100000 --failure-probability 0.1
```

## Evaluate resilience and statistical stability

Evaluate every available saved model on one identical request stream:

```powershell
.venv\Scripts\python.exe -m cloud_edge_marl.evaluate --requests 100 --seed 0 --failure-probability 0.1
```

Run ten seeds under both failure-free and intermittent conditions:

```powershell
.venv\Scripts\python.exe -m cloud_edge_marl.run_experiments --seeds 0 1 2 3 4 5 6 7 8 9 --failure-probabilities 0 0.1
```

The multi-agent actor receives dynamic node rows within two topology hops,
boundary-link aggregates, and a globally computed feasibility mask. The MAPPO
critic receives centralized observations during training. Evaluation uses the
actor with the oracle mask.
