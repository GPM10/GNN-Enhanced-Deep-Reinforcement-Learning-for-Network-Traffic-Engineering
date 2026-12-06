# Cloud-edge orchestration benchmark

[Results tables](tables.md) · [Raw episode data](results.json) · [Mathematical system model](system_model.md)

## Findings

- **Placement performance.** Greedy earned the highest mean test return without
  failures at all three sizes. At failure probability 0.1, IPPO led on seven
  nodes (43.87 versus Greedy's 38.45). GCN-IPPO led on 13 nodes (52.27 versus
  42.53) and 25 nodes (52.99 versus 45.29). At 25 nodes, PPO had the highest
  mean acceptance rate under failures (71.61%), and GCN-IPPO earned the highest
  return with lower tail latency than PPO.
- **Training stability.** All method and topology groups improved on average
  from initialization. Across the 36 learned runs, 23 finished below an earlier
  validation checkpoint. The observed curves leave convergence unresolved at
  8,192 training decisions.
- **Scalability.** GCN-IPPO's median simulator evaluation time rose from
  1.31 to 1.77 ms per decision between seven and 25 nodes under failures.
  At 25 nodes it took 1.33 ms for IPPO and 0.84 ms for Greedy. These are
  simulator timings with the workload held fixed.

## Experimental design

The benchmark compares Greedy, centralized maskable PPO, IPPO with an MLP,
shared-actor MAPPO, and GCN-assisted IPPO. All report globally masked execution.
Only the GCN variant represents GNN-assisted IPPO in this study. Each learned
method starts from fresh parameters for training seeds 0, 101, and 202.
Each run receives 8,192 aggregate simulator decisions. The IPPO variants divide
that budget equally across the source policies, so the 4-, 8-, and 16-source
ensembles receive 2,048, 1,024, and 512 training decisions per policy respectively.

Training uses failure probability 0.1. The validation evaluation uses request
seeds 1000–1002 at initialization and each quarter of the training budget.
Final test evaluation uses eight held-out 64-request streams (seeds 2000–2007)
per policy and condition, at per-tick node failure probabilities 0 and 0.1.
Every method receives the same workload for a given topology and evaluation seed.
Policy waits can shift the simulator clock relative to request arrivals, so
matching the RNG seed does not align failure exposure by request. Training policies
also differ in architecture, rollout data, and optimizer schedules. IPPO trains
on one source at a time, while PPO and MAPPO train on the combined workload.
The results describe these implementations at this budget. Between-training-seed
dispersion uses three replicates and should be treated as descriptive.

The 7-node topology is the original. The 13- and 25-node graphs add identical
regions around one shared cloud. Each region has four far-edge sources, two edge
servers, and seven links including its cloud uplinks. Every size uses the same
episode length and aggregate training budget. Demand per source therefore falls
as sources are added. This experiment measures scaling with increasing candidate
hosts and agents at a fixed offered load. Policies are retrained at every size.
Evaluation time is one-thread CPU wall time and includes environment, mask and
policy computation. Training timing excludes validation runs and initialization.

## Figures

- [Policy comparison on seven nodes](comparison.pdf). Each point is one
  trained policy's mean over the eight test seeds. The horizontal mark is the mean
  across training seeds. Greedy contributes a single fixed-policy mean.
- [Learning curves](learning_curves.pdf). Thin traces show individual training
  seeds and bold traces show their mean. The dashed line is Greedy on the same
  validation stream set. The stability table includes the last checkpoint change
  and counts of runs finishing below an earlier checkpoint.
- [Scalability](scalability.pdf). Held-out return, median evaluation time per
  simulator decision, and median training time by topology size at failure
  probability 0.1. Portable PNG versions are included next to the PDFs.

## Mask audit

For each topology the audit constructs an AR request at `far_edge_0` with
a feasible host three hops away. Making only that hidden host's online flag false
leaves the entire actor observation byte-for-byte identical and clears the host's
mask bit. This is a counterexample to the mask being a function of the reported
actor observation. A separate intervention changes the load on an edge connecting
a visible node to a hidden one. The actor observation changes because visible
nodes aggregate load over all incident links. Local training and shared evaluation
use the simulator mask. The same mask is also exposed in the environment info.
The benchmark retains these interfaces and records the two interventions in the
raw data.

## Communication overhead

The simulator passes observations and masks by in-process calls. The actors
exchange zero explicit peer messages in the implementation. They interact via
shared resource reservations, and the GCN computes its messages in memory.
There is no network transport to instrument in this benchmark.

The communication table estimates payload-only overhead for a deployment that
pulls one snapshot from each distinct nonlocal node within two hops. An
8-byte poll and 32-byte reply travel along a shortest hop path with no batching
or caching. For remote node $v$ at distance $d(i,v)$ from source $i$, this
costs $2d(i,v)$ packet-hops and $40d(i,v)$ byte-hops. A refresh at every source
sums that cost across all sources. With one active source per simulator decision,
the per-decision estimate is the mean of source costs under uniform source
selection. Each source has exactly one other source two hops away in this
graph family. Its peer snapshot accounts for 80 of the 280 modeled byte-hops
per decision. The other 200 byte-hops retrieve edge and cloud state. Snapshots
assume boundary-link aggregates are computed by each
reporting node. Headers, retransmissions, contention, sampling staleness and
failure routing are excluded. The packed mask size is only the oracle reply's
payload. The oracle also needs global state collection and request inputs, so
the reply size cannot be used as the total cost of global feasibility.

## Reproduce

From the repository root with the V2 dependencies installed:

```powershell
.venv\Scripts\python.exe -B -m cloud_edge_marl.research_benchmark
.venv\Scripts\python.exe -B -m cloud_edge_marl.research_figures
```

The benchmark records the seed lists, rollout length, topology settings, and
package versions in the result. Wall-clock timings vary with hardware and system load.
