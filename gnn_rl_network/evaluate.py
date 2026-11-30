import argparse
from pathlib import Path

import torch
from network_env import NetworkEnvironment
from traffic_generator import TrafficGenerator
from baseline_routing import BaselineRouting
from rl_agent import NetworkRoutingEnv, train_rl_agent
from gnn_model import GNNModel, GNNEmbedding, SUPPORTED_GNN_MODELS
from stable_baselines3 import PPO
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
GNN_WEIGHTS = ARTIFACT_DIR / "gnn_pretrained.pt"
PPO_WEIGHTS = ARTIFACT_DIR / "ppo_gnn.zip"


def build_gnn_embedder(
    hidden_channels=64,
    embedding_dim=32,
    weights_path: Path = GNN_WEIGHTS,
    model_type="gcn",
):
    num_node_features = 3
    gnn = GNNModel(num_node_features, hidden_channels, embedding_dim, model_type=model_type)
    if weights_path and weights_path.exists():
        state = torch.load(weights_path, map_location="cpu")
        try:
            gnn.load_state_dict(state)
            print(f"Loaded pretrained GNN weights from {weights_path}")
        except RuntimeError as exc:
            print(f"Could not load pretrained weights ({exc}); using random init instead.")
    else:
        print("No pretrained GNN weights found; using random initialization.")
    return GNNEmbedding(gnn)

def rollout_rl_policy(env, model, flows, seed=0):
    total_reward = 0.0
    total_latency = 0.0
    successful_flows = 0
    paths = []

    for index, (source, target, amount) in enumerate(flows):
        obs, _ = env.reset(
            seed=seed + index,
            options={
                "source": source,
                "target": target,
                "demand": amount,
                "reset_loads": index == 0,
                "apply_background": False,
            },
        )
        finished = False
        while not finished:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            finished = terminated or truncated

        if env.current_node == target:
            successful_flows += 1
            total_latency += env.network_env.get_latency(env.path) * amount
        paths.append(list(env.path))

    return {
        'total_latency': total_latency,
        'successful_flows': successful_flows,
        'success_rate': successful_flows / len(flows) if flows else 0.0,
        'network_utilization': env.network_env.get_network_utilization(),
        'max_utilization': env.network_env.get_max_utilization(),
        'total_reward': total_reward,
        'paths': paths,
    }

def evaluate_methods(rl_model_path=PPO_WEIGHTS, rl_timesteps=0, gnn_model="gcn", gnn_weights=GNN_WEIGHTS, seed=0):
    flow_env = NetworkEnvironment(seed=seed)
    traffic_gen = TrafficGenerator(flow_env, seed=seed)
    traffic_gen.set_fixed_flows()
    flows = traffic_gen.get_flows()

    # Shortest Path
    sp_env = NetworkEnvironment(seed=seed)
    sp_results = BaselineRouting(sp_env, seed=seed).simulate_traffic(flows)
    print("Shortest Path:", sp_results)

    # Random
    random_env = NetworkEnvironment(seed=seed)
    random_results = BaselineRouting(random_env, seed=seed).simulate_random_traffic(flows)
    print("Random:", random_results)

    # RL with GNN embeddings
    gnn_embedder = build_gnn_embedder(weights_path=Path(gnn_weights), model_type=gnn_model)
    rl_env = NetworkRoutingEnv(
        NetworkEnvironment(seed=seed),
        gnn_embedder=gnn_embedder,
        max_steps=32,
    )

    rl_model = None
    if rl_model_path and Path(rl_model_path).exists():
        rl_model = PPO.load(rl_model_path, env=rl_env)
        print(f"Loaded PPO policy from {rl_model_path}")
    elif rl_timesteps > 0:
        training_env = NetworkRoutingEnv(
            NetworkEnvironment(seed=seed),
            source=(0, 0),
            target=(3, 3),
            gnn_embedder=gnn_embedder,
            randomize_endpoints=True,
            randomize_demand=True,
            background_flows=3,
            max_steps=32,
        )
        rl_model = train_rl_agent(training_env, total_timesteps=rl_timesteps, seed=seed)
        print("Trained fresh PPO policy for evaluation.")

    if rl_model is not None:
        rl_results = rollout_rl_policy(rl_env, rl_model, flows, seed=seed)
    else:
        rl_results = {
            'total_latency': None,
            'successful_flows': 0,
            'success_rate': 0.0,
            'network_utilization': None,
            'max_utilization': None,
            'total_reward': None,
            'paths': []
        }
    print("RL (GNN-enhanced):", rl_results)

    # Plot (skip RL metrics if unavailable)
    methods = ['Shortest Path', 'Random']
    latencies = [sp_results['total_latency'], random_results['total_latency']]
    max_utils = [sp_results['max_utilization'], random_results['max_utilization']]
    success_rates = [sp_results['success_rate'], random_results['success_rate']]
    if rl_results['total_latency'] is not None:
        methods.append('GNN + RL')
        latencies.append(rl_results['total_latency'])
        max_utils.append(rl_results['max_utilization'])
        success_rates.append(rl_results['success_rate'])

    fig, ax = plt.subplots(1, 3, figsize=(14, 5))
    ax[0].bar(methods, latencies)
    ax[0].set_title('Total Latency')
    ax[1].bar(methods, max_utils)
    ax[1].set_title('Max Utilization')
    ax[2].bar(methods, success_rates)
    ax[2].set_ylim(0, 1.05)
    ax[2].set_title('Flow Success Rate')
    plt.tight_layout()
    chart_path = ARTIFACT_DIR / "evaluation_metrics.png"
    fig.savefig(chart_path)
    print(f"Saved evaluation plot to {chart_path}")

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate routing methods with optional GNN-enhanced RL.")
    parser.add_argument("--rl-model", type=str, default=str(PPO_WEIGHTS), help="Path to saved PPO policy.")
    parser.add_argument("--rl-timesteps", type=int, default=0, help="Train a fresh PPO policy if no saved model exists.")
    parser.add_argument("--gnn-model", choices=SUPPORTED_GNN_MODELS, default="gcn", help="GNN encoder architecture.")
    parser.add_argument("--gnn-weights", type=str, default=str(GNN_WEIGHTS), help="Path to pretrained GNN encoder weights.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed used by every evaluated method.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_methods(
        rl_model_path=Path(args.rl_model),
        rl_timesteps=args.rl_timesteps,
        gnn_model=args.gnn_model,
        gnn_weights=Path(args.gnn_weights),
        seed=args.seed,
    )
