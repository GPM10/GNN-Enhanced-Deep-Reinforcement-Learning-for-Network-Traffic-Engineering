"""Train independent PPO policies for the far-edge orchestration agents."""

import argparse
import json
from pathlib import Path

from sb3_contrib import MaskablePPO

from .cloud_edge_env import CloudEdgeEnv, build_default_topology
from .graph_encoder import CloudEdgeGraphEncoder, SUPPORTED_ENCODERS
from .multi_agent_env import LocalAgentEnv


ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_IPPO_DIR = ARTIFACT_DIR / "ippo"


def train_ippo(
    total_timesteps=25_000,
    num_requests=50,
    seed=0,
    model_type="mlp",
    n_steps=256,
    batch_size=64,
    failure_probability=0.0,
    verbose=1,
    topology_factory=build_default_topology,
    device="auto",
):
    topology = CloudEdgeEnv(num_requests=0, topology_factory=topology_factory)
    models = {}
    for index, agent_id in enumerate(topology.source_nodes):
        graph_policy = model_type in SUPPORTED_ENCODERS
        env = LocalAgentEnv(
            agent_id,
            num_requests=num_requests,
            seed=seed + index,
            representation="graph" if graph_policy else "flat",
            failure_probability=failure_probability,
            topology_factory=topology_factory,
        )
        policy_kwargs = {}
        policy = "MlpPolicy"
        if graph_policy:
            policy = "MultiInputPolicy"
            policy_kwargs = {
                "features_extractor_class": CloudEdgeGraphEncoder,
                "features_extractor_kwargs": {
                    "encoder_type": model_type,
                    "topology_factory": topology_factory,
                },
                "net_arch": {"pi": [64, 64], "vf": [64, 64]},
            }
        model = MaskablePPO(
            policy,
            env,
            learning_rate=3e-4,
            n_steps=n_steps,
            batch_size=batch_size,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=seed + index,
            device=device,
        )
        if total_timesteps:
            model.learn(total_timesteps=total_timesteps)
        models[agent_id] = model
    return models


def save_ippo(models, output_dir=DEFAULT_IPPO_DIR, model_type="mlp", metadata=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for agent_id, model in models.items():
        path = output_dir / f"{model_type}_{agent_id}.zip"
        model.save(path)
        files[agent_id] = path.name
    manifest = {
        "algorithm": "ippo",
        "model_type": model_type,
        "representation": "graph" if model_type in SUPPORTED_ENCODERS else "flat",
        "models": files,
        **(metadata or {}),
    }
    (output_dir / f"{model_type}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_ippo(model_dir=DEFAULT_IPPO_DIR, model_type="mlp"):
    model_dir = Path(model_dir)
    manifest = json.loads(
        (model_dir / f"{model_type}_manifest.json").read_text(encoding="utf-8")
    )
    models = {
        agent_id: MaskablePPO.load(model_dir / filename)
        for agent_id, filename in manifest["models"].items()
    }
    return models, manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Train independent PPO agents.")
    parser.add_argument("--timesteps", type=int, default=25_000, help="Timesteps per agent.")
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--model-type", choices=("mlp", *SUPPORTED_ENCODERS), default="mlp"
    )
    parser.add_argument("--failure-probability", type=float, default=0.0)
    parser.add_argument("--n-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_IPPO_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    models = train_ippo(
        total_timesteps=args.timesteps,
        num_requests=args.requests,
        seed=args.seed,
        model_type=args.model_type,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        failure_probability=args.failure_probability,
    )
    save_ippo(
        models,
        args.output_dir,
        args.model_type,
        {
            "seed": args.seed,
            "timesteps_per_agent": args.timesteps,
            "failure_probability": args.failure_probability,
        },
    )
    print(f"Saved {args.model_type.upper()} IPPO policies to {args.output_dir}")


if __name__ == "__main__":
    main()
