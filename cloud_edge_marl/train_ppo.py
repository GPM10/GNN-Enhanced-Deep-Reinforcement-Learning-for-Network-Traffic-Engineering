import argparse
from pathlib import Path

from sb3_contrib import MaskablePPO

from .cloud_edge_env import CloudEdgeEnv, build_default_topology


ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_MODEL_PATH = ARTIFACT_DIR / "centralized_maskable_ppo.zip"


def train_centralized_ppo(
    total_timesteps=100_000,
    num_requests=100,
    seed=0,
    n_steps=512,
    batch_size=64,
    failure_probability=0.0,
    verbose=1,
    topology_factory=build_default_topology,
    device="auto",
):
    env = CloudEdgeEnv(
        num_requests=num_requests,
        seed=seed,
        failure_probability=failure_probability,
        topology_factory=topology_factory,
    )
    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=n_steps,
        batch_size=batch_size,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        verbose=verbose,
        seed=seed,
        device=device,
    )
    if total_timesteps:
        model.learn(total_timesteps=total_timesteps)
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Train centralized mask-aware PPO for V2.")
    parser.add_argument("--timesteps", type=int, default=100_000, help="Training timesteps.")
    parser.add_argument("--requests", type=int, default=100, help="Requests per training episode.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--n-steps", type=int, default=512, help="PPO rollout length.")
    parser.add_argument("--batch-size", type=int, default=64, help="PPO minibatch size.")
    parser.add_argument("--failure-probability", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH, help="Model output path.")
    return parser.parse_args()


def main():
    args = parse_args()
    model = train_centralized_ppo(
        total_timesteps=args.timesteps,
        num_requests=args.requests,
        seed=args.seed,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        failure_probability=args.failure_probability,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"Saved centralized PPO policy to {args.output}")


if __name__ == "__main__":
    main()
