"""Generate publication figures and Markdown tables from the benchmark JSON."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .research_benchmark import METHODS


LABELS = {
    "greedy": "Greedy", "ppo": "PPO", "ippo": "IPPO", "mappo": "MAPPO",
    "gcn_ippo": "GCN-IPPO",
}
COLORS = dict(zip(METHODS, ("#303030", "#0072B2", "#D55E00", "#009E73", "#A44C89")))


def cohorts(topology, method):
    return [run for run in topology["runs"] if run["method"] == method]


def episode_mean(episodes, metric, failure):
    subset = [episode for episode in episodes if episode["failure_probability"] == failure]
    return np.mean([episode[metric] for episode in subset])


def test_values(topology, method, metric, failure):
    return [episode_mean(run["test"], metric, failure) for run in cohorts(topology, method)]


def save(figure, directory, name):
    figure.savefig(directory / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(directory / f"{name}.png", dpi=180)
    plt.close(figure)


def performance(topology, directory):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for axis, failure in zip(axes, (0.0, 0.1)):
        for index, method in enumerate(METHODS):
            values = test_values(topology, method, "total_reward", failure)
            axis.scatter(np.full(len(values), index), values, color=COLORS[method], alpha=0.65)
            axis.scatter(index, np.mean(values), color=COLORS[method], marker="_", s=380)
        axis.set(
            title=f"Failure probability {failure:g}", xticks=range(len(METHODS)),
            xticklabels=list(LABELS.values()), ylabel="Return per episode",
        )
        axis.tick_params(axis="x", labelrotation=25)
        axis.grid(axis="y", alpha=0.25)
    save(figure, directory, "comparison")


def learning_curves(topologies, directory, failure):
    figure, axes = plt.subplots(1, len(topologies), figsize=(12, 3.6), layout="constrained", squeeze=False)
    for axis, (size, topology) in zip(axes[0], topologies.items()):
        greedy = cohorts(topology, "greedy")[0]
        baseline = episode_mean(greedy["validation"], "total_reward", failure)
        axis.axhline(baseline, linestyle="--", color=COLORS["greedy"], label=LABELS["greedy"])
        for method in METHODS[1:]:
            runs = cohorts(topology, method)
            steps = [item["steps"] for item in runs[0]["checkpoints"]]
            values = np.asarray([
                [episode_mean(item["episodes"], "total_reward", failure) for item in run["checkpoints"]]
                for run in runs
            ])
            for trace in values:
                axis.plot(steps, trace, linewidth=0.7, alpha=0.25, color=COLORS[method])
            axis.plot(steps, values.mean(axis=0), marker="o", markersize=3,
                      color=COLORS[method], label=LABELS[method])
        axis.set(title=f"{size} nodes", xlabel="Training decisions")
        axis.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Validation return per episode")
    axes[0, -1].legend(fontsize=8, loc="best")
    save(figure, directory, "learning_curves")


def scaling(topologies, directory, failure):
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    sizes = [int(size) for size in topologies]
    for method in METHODS:
        returns = []
        test_times = []
        train_times = []
        for topology in topologies.values():
            returns.append(np.mean(test_values(topology, method, "total_reward", failure)))
            runs = cohorts(topology, method)
            test_times.append(1000 * np.median([
                ep["elapsed_seconds"] / ep["steps"]
                for run in runs for ep in run["test"] if ep["failure_probability"] == failure
            ]))
            if method != "greedy":
                train_times.append(np.median([run["training_seconds"] for run in runs]))
        for axis, values in zip(axes, (returns, test_times, train_times)):
            if values:
                axis.plot(sizes, values, marker="o", color=COLORS[method], label=LABELS[method])
    for axis, ylabel in zip(axes, ("Test return per episode", "Evaluation ms per decision", "Training seconds")):
        axis.set(xlabel="Topology nodes", ylabel=ylabel, xticks=sizes)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    save(figure, directory, "scalability")


def describe(values, digits=2):
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


def write_tables(topologies, directory, configuration):
    test_count = len(configuration["test_seeds"])
    failure_training = configuration["training_failure"]
    rows = [
        "# Benchmark tables", "",
        "Cells report mean ± sample standard deviation across training seeds after averaging the",
        f"{test_count} held-out episodes per failure condition within each seed. Greedy has one fixed",
        "policy, so its reported value is the mean across the same test streams.",
        "Latency is the mean of per-episode p95 values for accepted requests. Reward differences",
        "pair each trained policy with Greedy on the same test workload seeds.", "",
    ]
    for size, topology in topologies.items():
        rows.extend([
            f"## {size} nodes", "",
            "| Failure probability | Method | Return | Δ return vs Greedy | Accepted (%) | p95 latency (ms) |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for failure in (0.0, 0.1):
            baseline = test_values(topology, "greedy", "total_reward", failure)[0]
            for method in METHODS:
                returns = test_values(topology, method, "total_reward", failure)
                accepted = test_values(topology, method, "acceptance_rate", failure)
                p95 = test_values(topology, method, "p95_latency", failure)
                difference = describe([value - baseline for value in returns]) if method != "greedy" else "—"
                rows.append(
                    f"| {failure:g} | {LABELS[method]} | {describe(returns)} | {difference} | "
                    f"{describe([100 * value for value in accepted])} | {describe(p95)} |"
                )
        rows.append("")
    rows.extend([
        f"## Learning stability at failure probability {failure_training:g}", "",
        "Start and end use the same validation seeds. Final-step change is end minus the",
        "preceding checkpoint. End below peak counts training runs that finished below an",
        "earlier sampled checkpoint. Checkpoints are too sparse to establish convergence.", "",
        "| Nodes | Method | Untrained | Final | Final-step change | End below peak |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ])
    for size, topology in topologies.items():
        for method in METHODS[1:]:
            values = np.asarray([
                [episode_mean(item["episodes"], "total_reward", failure_training)
                 for item in run["checkpoints"]]
                for run in cohorts(topology, method)
            ])
            below_peak = np.count_nonzero(values[:, -1] < values[:, :-1].max(axis=1))
            rows.append(
                f"| {size} | {LABELS[method]} | {describe(values[:, 0])} | {describe(values[:, -1])} | "
                f"{describe(values[:, -1] - values[:, -2])} | {below_peak}/{len(values)} |"
            )
    rows.extend([
        "", f"## Runtime at failure probability {failure_training:g}", "",
        "| Nodes | Method | Median evaluation ms/decision | Median training seconds |",
        "| ---: | --- | ---: | ---: |",
    ])
    for size, topology in topologies.items():
        for method in METHODS:
            runs = cohorts(topology, method)
            evaluation_ms = 1000 * np.median([
                ep["elapsed_seconds"] / ep["steps"]
                for run in runs for ep in run["test"]
                if ep["failure_probability"] == failure_training
            ])
            training = (
                "—" if method == "greedy"
                else f"{np.median([run['training_seconds'] for run in runs]):.2f}"
            )
            rows.append(f"| {size} | {LABELS[method]} | {evaluation_ms:.3f} | {training} |")
    rows.extend([
        "", "## Modeled telemetry cost", "",
        "| Nodes | Sources | Snapshots per decision | Packet-hops per decision | Byte-hops per decision | Byte-hops for a refresh at every source | Packed oracle reply bytes |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for size, topology in topologies.items():
        audit = topology["audit"]
        telemetry = audit["telemetry_by_source"]
        rows.append(
            f"| {size} | {len(telemetry)} | {np.mean([row['remote_snapshots'] for row in telemetry]):g} | "
            f"{np.mean([row['packet_hops'] for row in telemetry]):g} | "
            f"{np.mean([row['byte_hops'] for row in telemetry]):g} | "
            f"{sum(row['byte_hops'] for row in telemetry)} | {audit['packed_oracle_mask_bytes']} |"
        )
    (directory / "tables.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path("cloud_edge_marl/research/results.json"))
    args = parser.parse_args()
    directory = args.results.parent
    result = json.loads(args.results.read_text(encoding="utf-8"))
    topologies = dict(sorted(result["topologies"].items(), key=lambda entry: int(entry[0])))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    performance(next(iter(topologies.values())), directory)
    learning_curves(topologies, directory, result["configuration"]["training_failure"])
    scaling(topologies, directory, result["configuration"]["training_failure"])
    write_tables(topologies, directory, result["configuration"])


if __name__ == "__main__":
    main()
