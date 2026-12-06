"""Minimal MAPPO implementation with decentralized actors and a centralized critic."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .multi_agent_env import MultiAgentCloudEdgeEnv


ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_MAPPO_PATH = ARTIFACT_DIR / "mappo.pt"


class ActorCritic(nn.Module):
    def __init__(self, local_dim, global_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(local_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(global_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def distribution(self, local_observation, action_mask):
        logits = self.actor(local_observation)
        logits = logits.masked_fill(~action_mask.bool(), -1e9)
        return Categorical(logits=logits)

    def value(self, global_observation):
        return self.critic(global_observation).squeeze(-1)


class MAPPO:
    def __init__(
        self,
        local_dim,
        global_dim,
        action_dim,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
        seed=0,
    ):
        local_dim = int(local_dim)
        global_dim = int(global_dim)
        action_dim = int(action_dim)
        learning_rate = float(learning_rate)
        gamma = float(gamma)
        gae_lambda = float(gae_lambda)
        clip_range = float(clip_range)
        entropy_coef = float(entropy_coef)
        value_coef = float(value_coef)
        seed = int(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.config = {
            "local_dim": local_dim,
            "global_dim": global_dim,
            "action_dim": action_dim,
            "learning_rate": learning_rate,
            "gamma": gamma,
            "gae_lambda": gae_lambda,
            "clip_range": clip_range,
            "entropy_coef": entropy_coef,
            "value_coef": value_coef,
            "seed": seed,
        }
        self.policy = ActorCritic(local_dim, global_dim, action_dim)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)

    def predict(self, observation, action_masks, deterministic=True):
        local = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
        mask = torch.as_tensor(action_masks, dtype=torch.bool).unsqueeze(0)
        with torch.no_grad():
            distribution = self.policy.distribution(local, mask)
            action = torch.argmax(distribution.logits, dim=-1) if deterministic else distribution.sample()
        return int(action.item()), None

    def learn(
        self,
        env,
        total_timesteps=100_000,
        rollout_steps=256,
        update_epochs=4,
        batch_size=64,
        after_update=None,
    ):
        observation, _ = env.reset(seed=self.config["seed"])
        completed_steps = 0
        while completed_steps < total_timesteps:
            rollout = {key: [] for key in (
                "local", "global", "mask", "action", "log_prob", "reward", "done", "value"
            )}
            count = min(rollout_steps, total_timesteps - completed_steps)
            for _ in range(count):
                local = torch.as_tensor(observation, dtype=torch.float32)
                global_observation = torch.as_tensor(env._get_observation(), dtype=torch.float32)
                mask = torch.as_tensor(env.action_masks(), dtype=torch.bool)
                with torch.no_grad():
                    distribution = self.policy.distribution(local.unsqueeze(0), mask.unsqueeze(0))
                    action = distribution.sample().squeeze(0)
                    log_prob = distribution.log_prob(action.unsqueeze(0)).squeeze(0)
                    value = self.policy.value(global_observation.unsqueeze(0)).squeeze(0)
                next_observation, reward, terminated, truncated, _ = env.step(action.item())
                done = terminated or truncated
                for key, value_item in (
                    ("local", local), ("global", global_observation), ("mask", mask),
                    ("action", action), ("log_prob", log_prob), ("reward", float(reward)),
                    ("done", float(done)), ("value", value),
                ):
                    rollout[key].append(value_item)
                observation = next_observation
                completed_steps += 1
                if done:
                    observation, _ = env.reset()

            with torch.no_grad():
                bootstrap = self.policy.value(
                    torch.as_tensor(env._get_observation(), dtype=torch.float32).unsqueeze(0)
                ).item()
            advantages = np.zeros(count, dtype=np.float32)
            last_gae = 0.0
            values = [float(item.item()) for item in rollout["value"]]
            for index in reversed(range(count)):
                nonterminal = 1.0 - rollout["done"][index]
                next_value = bootstrap if index == count - 1 else values[index + 1]
                delta = (
                    rollout["reward"][index]
                    + self.config["gamma"] * next_value * nonterminal
                    - values[index]
                )
                last_gae = delta + self.config["gamma"] * self.config["gae_lambda"] * nonterminal * last_gae
                advantages[index] = last_gae
            returns = advantages + np.asarray(values, dtype=np.float32)
            self._update(rollout, advantages, returns, update_epochs, batch_size)
            if after_update is not None:
                after_update(self, completed_steps)
        return self

    def _update(self, rollout, advantages, returns, update_epochs, batch_size):
        local = torch.stack(rollout["local"])
        global_observations = torch.stack(rollout["global"])
        masks = torch.stack(rollout["mask"])
        actions = torch.stack(rollout["action"]).long()
        old_log_probs = torch.stack(rollout["log_prob"])
        advantages = torch.as_tensor(advantages)
        advantages = (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-8
        )
        returns = torch.as_tensor(returns)
        indices = np.arange(len(local))
        for _ in range(update_epochs):
            np.random.shuffle(indices)
            for start in range(0, len(indices), batch_size):
                batch = torch.as_tensor(indices[start : start + batch_size], dtype=torch.long)
                distribution = self.policy.distribution(local[batch], masks[batch])
                log_probs = distribution.log_prob(actions[batch])
                ratio = torch.exp(log_probs - old_log_probs[batch])
                unclipped = ratio * advantages[batch]
                clipped = torch.clamp(
                    ratio, 1.0 - self.config["clip_range"], 1.0 + self.config["clip_range"]
                ) * advantages[batch]
                actor_loss = -torch.min(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(
                    self.policy.value(global_observations[batch]), returns[batch]
                )
                loss = (
                    actor_loss
                    + self.config["value_coef"] * value_loss
                    - self.config["entropy_coef"] * distribution.entropy().mean()
                )
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "state_dict": self.policy.state_dict()}, path)

    @classmethod
    def load(cls, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**payload["config"])
        model.policy.load_state_dict(payload["state_dict"])
        return model


def train_mappo(
    total_timesteps=100_000,
    num_requests=100,
    seed=0,
    failure_probability=0.0,
    rollout_steps=256,
    batch_size=64,
):
    env = MultiAgentCloudEdgeEnv(
        num_requests=num_requests,
        seed=seed,
        representation="flat",
        failure_probability=failure_probability,
    )
    model = MAPPO(
        local_dim=env.observation_builder.flat_space.shape[0],
        global_dim=env.central_observation_space.shape[0],
        action_dim=env.action_space.n,
        seed=seed,
    )
    return model.learn(
        env,
        total_timesteps=total_timesteps,
        rollout_steps=rollout_steps,
        batch_size=batch_size,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train shared-actor MAPPO.")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--failure-probability", type=float, default=0.0)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path, default=DEFAULT_MAPPO_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    model = train_mappo(
        args.timesteps,
        args.requests,
        args.seed,
        args.failure_probability,
        args.rollout_steps,
        args.batch_size,
    )
    model.save(args.output)
    print(f"Saved MAPPO policy to {args.output}")


if __name__ == "__main__":
    main()
