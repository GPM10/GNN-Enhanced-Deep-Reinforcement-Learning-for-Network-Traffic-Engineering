import argparse
import json
from pathlib import Path

from sb3_contrib import MaskablePPO

from .baseline_allocation import GreedyAllocator, RandomAllocator
from .cloud_edge_env import CloudEdgeEnv
from .service_generator import ServiceGenerator
from .trace import record_allocator_episode, record_ppo_episode
from .train_ppo import DEFAULT_MODEL_PATH


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "dashboard" / "dist" / "data.js"


def export_dashboard_data(num_requests=100, seed=0, model_path=DEFAULT_MODEL_PATH):
    template = CloudEdgeEnv(num_requests=0)
    requests = ServiceGenerator(template.source_nodes, seed=seed).generate(num_requests)
    traces = {
        "random": record_allocator_episode(
            CloudEdgeEnv(requests=requests, seed=seed),
            RandomAllocator(seed=seed),
            seed=seed,
            method="Random",
        ),
        "greedy": record_allocator_episode(
            CloudEdgeEnv(requests=requests, seed=seed),
            GreedyAllocator(),
            seed=seed,
            method="Greedy",
        ),
    }
    model_path = Path(model_path)
    if model_path.exists():
        model = MaskablePPO.load(model_path)
        traces["centralized_ppo"] = record_ppo_episode(
            CloudEdgeEnv(requests=requests, seed=seed),
            model,
            seed=seed,
            method="Centralized PPO",
        )
    return {
        "schema_version": 1,
        "seed": seed,
        "request_count": num_requests,
        "topology": {
            "nodes": traces["greedy"]["frames"][0]["nodes"],
            "links": traces["greedy"]["frames"][0]["links"],
        },
        "traces": traces,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Export V2 simulation traces for the dashboard.")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ppo-model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = parse_args()
    data = export_dashboard_data(args.requests, args.seed, args.ppo_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, separators=(",", ":"))
    args.output.write_text(f"window.CLOUD_EDGE_DATA={payload};\n", encoding="utf-8")
    print(f"Saved dashboard trace data to {args.output}")


if __name__ == "__main__":
    main()
