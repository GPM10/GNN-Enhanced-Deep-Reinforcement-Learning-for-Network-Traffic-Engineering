# Mathematical system model

The simulator is a finite-horizon, turn-based, partially observable placement problem.
A shared environment processes one request at a time. In the decentralized variants,
the request's source selects the active actor and all actors affect the same resource state.

## Physical network and workload

Let $G=(V,E)$ be the undirected graph. Node $v$ has CPU capacity $C_v$, RAM
capacity $M_v$, processing latency $p_v$, and online indicator $z_v(t)$.
Link $e$ has capacity $B_e$ and base latency $d_e$. At decision step $t$,
$x_v(t)$ and $y_v(t)$ are reserved CPU and RAM, and $b_e(t)$ is reserved
bandwidth. The active placements determine these reservations:

$$
x_v(t)=\sum_{k \in A_t:h_k=v}c_k,
\qquad y_v(t)=\sum_{k \in A_t:h_k=v}m_k,
\qquad b_e(t)=\sum_{k \in A_t:e\in P_k}q_k .
$$

A request $k=(s_k,c_k,m_k,q_k,\ell_k,\tau_k)$ specifies its source, CPU, RAM,
bandwidth, latency limit, and duration. The generator samples AR, VR, and
analytics profiles uniformly, samples a source uniformly, and draws bounded integer
demands and durations from the selected profile. The state also contains active
placement paths and expiry times, the current request, its wait count, and
the episode position. A decision advances the clock one tick. Reservations are
released when their expiry tick is reached. A wait leaves the request in place until
the second wait, which rejects it by default.

## Path selection and feasibility

For source $s_k$ and candidate host $v$, the simulator chooses a shortest path
in the subgraph induced by online nodes under the weights
$w_e(t)=d_e[1+b_e(t)/B_e]$. It then checks the selected path with the new
bandwidth reservation included. The placement latency is

$$
L(k,v,t)=p_v+\sum_{e\in P_{s_kv}(t)}
 d_e\left(1+\frac{b_e(t)+q_k}{B_e}\right).
$$

A host action is feasible when a path exists, both endpoints are online,
$x_v(t)+c_k\le C_v$, $y_v(t)+m_k\le M_v$,
$b_e(t)+q_k\le B_e$ on each path edge, and $L(k,v,t)\le\ell_k$.
The simulator tests the selected shortest path against all constraints. It does
not search for a second path if that path exceeds a bandwidth or latency limit.

Each tick, eligible online non-cloud nodes can fail with probability
$p_{\mathrm{fail}}$, and offline nodes can recover with probability $0.25$.
On host failure, the simulator releases the affected reservations and attempts
to place each disrupted service at the feasible host with the least latency.
A successful migration reserves resources for the remaining lifetime, and the
migration-latency metric adds 1 ms. A service is dropped if no feasible destination
exists. Existing services are checked for disruption when their host fails.

## Actions, rewards, and available information

The action set is $\mathcal A=V_{\mathrm{compute}}\cup\{\mathrm{wait},\mathrm{reject}\}$.
For accepted placements, the reward is $2-L(k,v,t)/\max(\ell_k,1)$. Explicit
rejection and wait-limit rejection score $-1$, a nonterminal wait scores $-0.05$,
and an invalid placement scores $-1.5$. The reported episode return is
$\sum_t r_t$. The learners use discounted returns with $\gamma=0.99$ and
generalized advantage estimation with $\lambda=0.95$. Future service disruptions
are recorded separately from placement reward.

Let $o_i(t)$ be the source actor's observation, and let $m_t(a)$ be the simulator's
Boolean feasibility mask. Wait stays available until its limit and reject stays
available during the episode. For finite actor logits $f_\theta$, the idealized
masked policy is

$$
\pi_\theta(a\mid o_i(t),m_t)=
\frac{m_t(a)\exp(f_\theta(o_i(t))_a)}
     {\sum_{a'\in\mathcal A}m_t(a')\exp(f_\theta(o_i(t))_{a'})}.
$$

Centralized PPO observes all node and link features. IPPO and GCN-IPPO learn
separate source policies. This implementation trains each IPPO policy on
requests from its own source, then evaluates the policies together in the shared
simulator. MAPPO uses a shared actor and a centralized value function $V_\phi(s_t)$
during training. At execution time, the actor receives the same local observation
and oracle mask as the other decentralized actors.

For the actor observations, dynamic node rows are reported within two graph hops
of the source. Visible rows aggregate incident link loads, including on edges
that cross the visibility boundary. Static node types are available over the full
graph. The GCN additionally receives the fixed full adjacency, performs two
graph-convolution layers, and concatenates the source embedding, the mean
visible-node embedding, request attributes, and context. The mask is computed
from global dynamic state and changes the support of the policy even when
$o_i(t)$ is unchanged. This system therefore provides oracle-assisted
decentralized action selection.

PPO and centralized-critic PPO background appear in the original algorithm
papers. [Schulman et al.](https://arxiv.org/abs/1707.06347)
[Yu et al.](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract.html)
