"""Train fresh policies, evaluate held-out streams, and record research measurements."""

import argparse
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import networkx as nx
import torch

from .baseline_allocation import GreedyAllocator
from .cloud_edge_env import CloudEdgeEnv, build_default_topology
from .evaluate import run_allocator, run_ippo, run_mappo, run_ppo
from .multi_agent_env import MultiAgentCloudEdgeEnv
from .service_generator import ServiceGenerator, ServiceRequest
from .train_ippo import train_ippo
from .train_mappo import MAPPO
from .train_ppo import train_centralized_ppo


METHODS = ("greedy", "ppo", "ippo", "mappo", "gcn_ippo")
METRICS = (
    "total_reward", "acceptance_rate", "p95_latency", "accepted", "invalid",
    "waits", "dropped_services", "service_disruptions", "steps",
)
FAILURE_PROBABILITIES = (0.0, 0.1)
TRAIN_FAILURE = 0.1
HOPS = 2
ROLLOUT = 64


def build_regional_topology(regions):
    """Replicate two-edge/four-source regions around the original shared cloud."""
    graph = build_default_topology()
    if regions < 1:
        raise ValueError("At least one region is required")
    template = graph.copy()
    for region in range(1, regions):
        names = {"cloud_0": "cloud_0"}
        for node, attributes in template.nodes(data=True):
            if node != "cloud_0":
                names[node] = f"region_{region}_{node}"
                graph.add_node(names[node], **attributes)
        for left, right, attributes in template.edges(data=True):
            graph.add_edge(names[left], names[right], **attributes)
    return graph


def episode(topology_factory, method, policy, seed, failure, requests, source_nodes):
    workload = ServiceGenerator(source_nodes, seed=seed).generate(requests)
    options = dict(
        requests=workload, failure_probability=failure, topology_factory=topology_factory,
    )
    start = perf_counter()
    if method == "greedy":
        result = run_allocator(CloudEdgeEnv(**options), GreedyAllocator(), seed)
    elif method == "ppo":
        result = run_ppo(CloudEdgeEnv(**options), policy, seed)
    else:
        env = MultiAgentCloudEdgeEnv(
            **options, observation_hops=HOPS,
            representation="graph" if method == "gcn_ippo" else "flat",
        )
        runner = run_mappo if method == "mappo" else run_ippo
        result = runner(env, policy, seed)
    return {
        "seed": seed, "failure_probability": failure,
        "elapsed_seconds": perf_counter() - start,
        **{metric: result[metric] for metric in METRICS},
    }


def evaluate(topology, method, policy, seeds, failures, requests):
    sources = CloudEdgeEnv(num_requests=0, topology_factory=topology).source_nodes
    return [
        episode(topology, method, policy, seed, failure, requests, sources)
        for failure in failures
        for seed in seeds
    ]


def train_and_evaluate(topology, method, seed, args):
    options = dict(
        num_requests=args.requests, seed=seed, failure_probability=TRAIN_FAILURE,
        topology_factory=topology,
    )
    every = args.steps // 4
    checkpoints = []
    train_seconds = 0.0
    started = None

    def record(model, steps):
        nonlocal train_seconds, started
        if started is not None:
            train_seconds += perf_counter() - started
        checkpoints.append({
            "steps": steps,
            "episodes": evaluate(
                topology, method, model, args.validation_seeds, (TRAIN_FAILURE,), args.requests,
            ),
        })
        started = perf_counter()

    if method == "mappo":
        env = MultiAgentCloudEdgeEnv(**options)
        policy = MAPPO(
            env.observation_space.shape[0], env.central_observation_space.shape[0],
            env.action_space.n, seed=seed,
        )
        record(policy, 0)

        def after_update(model, steps):
            if steps % every == 0:
                record(model, steps)

        policy.learn(env, args.steps, rollout_steps=ROLLOUT, after_update=after_update)
    else:
        options.update(total_timesteps=0, n_steps=ROLLOUT, verbose=0, device="cpu")
        if method == "ppo":
            policy = train_centralized_ppo(**options)
            models = [policy]
        else:
            policy = train_ippo(**options, model_type="gcn" if method == "gcn_ippo" else "mlp")
            models = list(policy.values())
        record(policy, 0)
        for steps in range(every, args.steps + 1, every):
            for model in models:
                model.learn(every // len(models), reset_num_timesteps=False)
            assert sum(model.num_timesteps for model in models) == steps
            record(policy, steps)
    return {
        "method": method, "training_seed": seed, "training_seconds": train_seconds,
        "checkpoints": checkpoints,
        "test": evaluate(
            topology, method, policy, args.test_seeds, FAILURE_PROBABILITIES, args.requests,
        ),
    }


def inspect_information(topology_factory):
    """Counterfactual audit and byte-hop counts for an on-demand telemetry model."""
    request = ServiceRequest(0, "far_edge_0", 2, 2, 1, 30, 3, "ar")
    env = MultiAgentCloudEdgeEnv(requests=[request], topology_factory=topology_factory)
    env.reset(seed=0)
    visible = nx.single_source_shortest_path_length(env.graph, request.source, cutoff=HOPS)
    hidden = next(node for node in env.compute_nodes if node not in visible)
    action = env.compute_nodes.index(hidden)
    original_observation = env.agent_observation()
    original_mask = env.action_masks()
    env.graph.nodes[hidden]["online"] = False
    changed_mask = env.action_masks()
    same_observation = bool((original_observation == env.agent_observation()).all())
    env.graph.nodes[hidden]["online"] = True
    boundary_edge = next(
        (left, right) for left, right in env.edges if (left in visible) != (right in visible)
    )
    env.graph.edges[boundary_edge]["load"] += 1
    boundary_changes_observation = bool((original_observation != env.agent_observation()).any())
    env.graph.edges[boundary_edge]["load"] -= 1
    assert same_observation and original_mask[action] and not changed_mask[action]
    assert boundary_changes_observation

    link_counts = []
    for source in env.source_nodes:
        distances = nx.single_source_shortest_path_length(env.graph, source, cutoff=HOPS)
        remote_hops = sum(distances.values())
        link_counts.append({
            "source": source, "remote_snapshots": len(distances) - 1,
            "packet_hops": 2 * remote_hops, "byte_hops": (8 + 32) * remote_hops,
        })
    return {
        "source": request.source, "hidden_host": hidden, "hidden_host_distance": nx.shortest_path_length(
            env.graph, request.source, hidden,
        ),
        "observation_identical": same_observation,
        "hidden_host_mask_before": bool(original_mask[action]),
        "hidden_host_mask_after": bool(changed_mask[action]),
        "boundary_edge": boundary_edge,
        "boundary_load_changes_observation": boundary_changes_observation,
        "packed_oracle_mask_bytes": (int(env.action_space.n) + 7) // 8,
        "telemetry_by_source": link_counts,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--steps", type=int, default=8192, help="Aggregate decisions per method.")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[0, 101, 202])
    parser.add_argument("--validation-seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    parser.add_argument("--test-seeds", type=int, nargs="+", default=list(range(2000, 2008)))
    parser.add_argument("--output", type=Path, default=Path("cloud_edge_marl/research/results.json"))
    args = parser.parse_args()
    if args.requests <= 0 or args.steps <= 0 or any(region <= 0 for region in args.regions):
        parser.error("Regions, steps and requests must be positive.")
    if len(args.regions) != len(set(args.regions)):
        parser.error("Region counts must be unique.")
    if any(args.steps % (4 * 4 * region * ROLLOUT) for region in args.regions):
        parser.error("Steps must divide into four checkpoints of whole per-agent rollouts for every size.")
    groups = [args.train_seeds, args.validation_seeds, args.test_seeds]
    if len(set(seed for group in groups for seed in group)) != sum(map(len, groups)):
        parser.error("Seed lists must contain unique and non-overlapping values.")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(1)
    result = {
        "configuration": {
            **{name: value for name, value in vars(args).items() if name != "output"},
            "rollout": ROLLOUT, "observation_hops": HOPS, "training_failure": TRAIN_FAILURE,
            "python": platform.python_version(), "platform": platform.platform(),
            "versions": {package: version(package) for package in (
                "torch", "torch-geometric", "stable-baselines3", "sb3-contrib", "networkx",
            )},
        },
        "topologies": {},
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    partial_path = args.output.with_suffix(".partial.json")
    for regions in args.regions:
        topology = partial(build_regional_topology, regions)
        graph = topology()
        runs = [{
            "method": "greedy", "training_seed": None,
            "test": evaluate(topology, "greedy", None, args.test_seeds, FAILURE_PROBABILITIES, args.requests),
            "validation": evaluate(topology, "greedy", None, args.validation_seeds, (TRAIN_FAILURE,), args.requests),
        }]
        result["topologies"][str(len(graph))] = {
            "regions": regions, "links": len(graph.edges), "audit": inspect_information(topology),
            "runs": runs,
        }
        for method in METHODS[1:]:
            for seed in args.train_seeds:
                print(f"{len(graph)} nodes | {method} | training seed {seed}", flush=True)
                runs.append(train_and_evaluate(topology, method, seed, args))
                partial_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    partial_path.replace(args.output)


if __name__ == "__main__":
    main()
