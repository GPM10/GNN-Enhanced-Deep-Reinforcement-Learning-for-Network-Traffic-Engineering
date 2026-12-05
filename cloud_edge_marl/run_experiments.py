"""Run repeatable multi-seed comparisons with confidence intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import evaluate_methods
from .train_ippo import DEFAULT_IPPO_DIR
from .train_mappo import DEFAULT_MAPPO_PATH
from .train_ppo import DEFAULT_MODEL_PATH


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "artifacts" / "multi_seed_results.json"
SCALAR_METRICS = (
    "total_reward",
    "acceptance_rate",
    "average_latency",
    "p95_latency",
    "average_sla_margin",
    "average_cpu_utilization",
    "average_link_utilization",
    "service_disruptions",
    "migration_success_rate",
    "dropped_services",
)


def summarize_runs(runs):
    methods = sorted({method for run in runs for method in run["results"]})
    summary = {}
    for method in methods:
        method_summary = {}
        for metric in SCALAR_METRICS:
            values = np.asarray(
                [run["results"][method][metric] for run in runs if method in run["results"]],
                dtype=float,
            )
            standard_error = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
            method_summary[metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "ci95": float(1.96 * standard_error),
            }
        if method != "greedy" and all("greedy" in run["results"] for run in runs):
            comparisons = [
                run["results"][method]["total_reward"]
                > run["results"]["greedy"]["total_reward"]
                for run in runs
                if method in run["results"]
            ]
            method_summary["reward_win_rate_vs_greedy"] = float(np.mean(comparisons))
        summary[method] = method_summary
    return summary


def run_experiments(
    seeds,
    failure_probabilities=(0.0, 0.1),
    num_requests=100,
    ppo_model=DEFAULT_MODEL_PATH,
    ippo_dir=DEFAULT_IPPO_DIR,
    mappo_model=DEFAULT_MAPPO_PATH,
):
    scenarios = {}
    for failure_probability in failure_probabilities:
        runs = []
        for seed in seeds:
            results = evaluate_methods(
                num_requests=num_requests,
                seed=seed,
                ppo_model_path=ppo_model,
                ippo_dir=ippo_dir,
                failure_probability=failure_probability,
                mappo_model_path=mappo_model,
            )
            runs.append({"seed": seed, "results": results})
        scenarios[str(failure_probability)] = {
            "failure_probability": failure_probability,
            "runs": runs,
            "summary": summarize_runs(runs),
        }
    return {
        "seeds": list(seeds),
        "num_requests": num_requests,
        "scenarios": scenarios,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run multi-seed orchestration experiments.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--failure-probabilities", type=float, nargs="+", default=[0.0, 0.1])
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--ppo-model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--ippo-dir", type=Path, default=DEFAULT_IPPO_DIR)
    parser.add_argument("--mappo-model", type=Path, default=DEFAULT_MAPPO_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = parse_args()
    results = run_experiments(
        args.seeds,
        args.failure_probabilities,
        args.requests,
        args.ppo_model,
        args.ippo_dir,
        args.mappo_model,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["scenarios"], indent=2))
    print(f"Saved multi-seed results to {args.output}")


if __name__ == "__main__":
    main()
