import argparse
import json
from pathlib import Path

from sb3_contrib import MaskablePPO

from .baseline_allocation import GreedyAllocator, RandomAllocator
from .cloud_edge_env import CloudEdgeEnv
from .service_generator import ServiceGenerator
from .train_ppo import DEFAULT_MODEL_PATH


RESULT_METRICS = (
    "accepted",
    "rejected",
    "invalid",
    "waits",
    "acceptance_rate",
    "average_latency",
    "p50_latency",
    "p95_latency",
    "average_sla_margin",
    "placement_counts",
    "average_cpu_utilization",
    "average_ram_utilization",
    "average_link_utilization",
    "peak_cpu_utilization",
    "peak_ram_utilization",
    "peak_link_utilization",
)


def _result_summary(info, total_reward, steps):
    return {
        "total_reward": total_reward,
        "steps": steps,
        **{metric: info[metric] for metric in RESULT_METRICS},
    }


def run_allocator(env, allocator, seed=0):
    _, info = env.reset(seed=seed)
    terminated = env.current_request is None
    total_reward = 0.0
    steps = 0
    while not terminated:
        action = allocator.select_action(env)
        _, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if truncated:
            break
    return _result_summary(info, total_reward, steps)


def run_ppo(env, model, seed=0):
    observation, info = env.reset(seed=seed)
    terminated = env.current_request is None
    total_reward = 0.0
    steps = 0
    while not terminated:
        action, _ = model.predict(
            observation,
            action_masks=env.action_masks(),
            deterministic=True,
        )
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if truncated:
            break
    return _result_summary(info, total_reward, steps)


def evaluate_baselines(num_requests=100, seed=0):
    template = CloudEdgeEnv(num_requests=0)
    requests = ServiceGenerator(template.source_nodes, seed=seed).generate(num_requests)
    allocators = {
        "random": RandomAllocator(seed=seed),
        "greedy": GreedyAllocator(),
    }
    results = {}
    for name, allocator in allocators.items():
        env = CloudEdgeEnv(requests=requests, seed=seed)
        results[name] = run_allocator(env, allocator, seed=seed)
    return results


def evaluate_methods(num_requests=100, seed=0, ppo_model_path=DEFAULT_MODEL_PATH):
    template = CloudEdgeEnv(num_requests=0)
    requests = ServiceGenerator(template.source_nodes, seed=seed).generate(num_requests)
    results = {}
    for name, allocator in {
        "random": RandomAllocator(seed=seed),
        "greedy": GreedyAllocator(),
    }.items():
        results[name] = run_allocator(
            CloudEdgeEnv(requests=requests, seed=seed), allocator, seed=seed
        )

    model_path = Path(ppo_model_path) if ppo_model_path else None
    if model_path and model_path.exists():
        model = MaskablePPO.load(model_path)
        results["centralized_ppo"] = run_ppo(
            CloudEdgeEnv(requests=requests, seed=seed), model, seed=seed
        )
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate V2 service-allocation methods.")
    parser.add_argument("--requests", type=int, default=100, help="Number of service requests.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--ppo-model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Optional centralized PPO model path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts" / "evaluation_results.json",
        help="JSON output path.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    results = evaluate_methods(args.requests, args.seed, args.ppo_model)
    print(json.dumps(results, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
