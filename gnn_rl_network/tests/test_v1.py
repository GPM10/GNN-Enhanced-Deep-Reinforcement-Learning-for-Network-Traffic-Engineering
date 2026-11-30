import sys
import unittest
from pathlib import Path

import numpy as np


MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from baseline_routing import BaselineRouting
from evaluate import rollout_rl_policy
from gnn_dataset import generate_congestion_samples
from network_env import NetworkEnvironment
from rl_agent import NetworkRoutingEnv


class GreedyGridPolicy:
    """Tiny deterministic policy used to exercise multi-flow evaluation."""

    def predict(self, observation, deterministic=True):
        x, y, tx, ty = observation[:4]
        if x < tx:
            return np.array(1), None
        if x > tx:
            return np.array(0), None
        if y < ty:
            return np.array(3), None
        return np.array(2), None


class V1RegressionTests(unittest.TestCase):
    def test_seed_reproduces_link_capacities(self):
        first = NetworkEnvironment(seed=7)
        second = NetworkEnvironment(seed=7)
        capacities_a = [data["capacity"] for _, _, data in first.G.edges(data=True)]
        capacities_b = [data["capacity"] for _, _, data in second.G.edges(data=True)]
        self.assertEqual(capacities_a, capacities_b)

    def test_random_route_is_valid_and_loop_free(self):
        env = NetworkEnvironment(seed=4)
        path = BaselineRouting(env, seed=4).random_routing((0, 0), (3, 3))
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (3, 3))
        self.assertEqual(len(path), len(set(path)))
        self.assertTrue(all(env.G.has_edge(a, b) for a, b in zip(path, path[1:])))

    def test_episode_truncates_at_internal_limit(self):
        env = NetworkRoutingEnv(
            NetworkEnvironment(seed=1),
            source=(0, 0),
            target=(3, 3),
            max_steps=3,
        )
        env.reset(seed=1)
        truncated = False
        for _ in range(3):
            _, _, _, truncated, _ = env.step(0)  # invalid move from the top row
        self.assertTrue(truncated)

    def test_rl_rollout_processes_the_same_flow_suite(self):
        flows = [((0, 0), (2, 1), 2), ((0, 2), (3, 0), 3), ((1, 2), (3, 3), 1)]
        env = NetworkRoutingEnv(NetworkEnvironment(seed=9), max_steps=16)
        results = rollout_rl_policy(env, GreedyGridPolicy(), flows, seed=9)
        self.assertEqual(results["successful_flows"], len(flows))
        self.assertEqual(len(results["paths"]), len(flows))
        self.assertGreater(results["total_latency"], 0)

    def test_pretraining_target_is_future_not_current_utilization(self):
        sample = generate_congestion_samples(num_samples=1, flows_per_sample=4, seed=3)[0]
        current_utilization = sample.x[:, 2]
        self.assertTrue(bool((sample.y > current_utilization).any()))


if __name__ == "__main__":
    unittest.main()
