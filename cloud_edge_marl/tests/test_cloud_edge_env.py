from functools import partial
import unittest

import torch
from stable_baselines3.common.env_checker import check_env

from cloud_edge_marl.baseline_allocation import GreedyAllocator, RandomAllocator
from cloud_edge_marl.cloud_edge_env import CloudEdgeEnv
from cloud_edge_marl.evaluate import run_allocator, run_ppo
from cloud_edge_marl.service_generator import ServiceGenerator, ServiceRequest
from cloud_edge_marl.trace import record_allocator_episode
from cloud_edge_marl.graph_encoder import CloudEdgeGraphEncoder
from cloud_edge_marl.multi_agent_env import LocalAgentEnv
from cloud_edge_marl.train_mappo import ActorCritic
from cloud_edge_marl.train_ppo import train_centralized_ppo
from cloud_edge_marl.research_benchmark import build_regional_topology, inspect_information


class CloudEdgeEnvironmentTests(unittest.TestCase):
    def test_service_generation_is_reproducible(self):
        sources = ("far_edge_0", "far_edge_1")
        first = ServiceGenerator(sources, seed=5).generate(10)
        second = ServiceGenerator(sources, seed=5).generate(10)
        self.assertEqual(first, second)

    def test_environment_passes_stable_baselines_check(self):
        check_env(CloudEdgeEnv(num_requests=8, seed=1), warn=True)

    def test_action_masks_match_action_space(self):
        env = CloudEdgeEnv(num_requests=4, seed=1)
        env.reset()
        mask = env.action_masks()
        self.assertEqual(len(mask), env.action_space.n)
        self.assertTrue(mask[env.reject_action])

    def test_observation_includes_progress_and_wait_state(self):
        env = CloudEdgeEnv(num_requests=4, seed=1)
        observation, _ = env.reset()
        self.assertEqual(observation[-2], 0.0)
        self.assertEqual(observation[-1], 0.0)
        observation, _, _, _, _ = env.step(env.wait_action)
        self.assertGreater(observation[-1], 0.0)
        observation, _, _, _, _ = env.step(env.reject_action)
        self.assertGreater(observation[-2], 0.0)
        self.assertEqual(observation[-1], 0.0)

    def test_episode_streams_vary_but_are_reproducible(self):
        first = CloudEdgeEnv(num_requests=5, seed=11)
        second = CloudEdgeEnv(num_requests=5, seed=11)
        first.reset()
        first_episode = list(first.requests)
        first.reset()
        second_episode = list(first.requests)
        second.reset()
        self.assertEqual(first_episode, second.requests)
        second.reset()
        self.assertEqual(second_episode, second.requests)
        self.assertNotEqual(first_episode, second_episode)

    def test_placement_reserves_resources(self):
        request = ServiceRequest(0, "far_edge_0", 2, 2, 1, 10.0, 4, "ar")
        env = CloudEdgeEnv(requests=[request], seed=2)
        env.reset(seed=2)
        host_action = env.compute_nodes.index("far_edge_0")
        _, _, terminated, _, info = env.step(host_action)
        self.assertTrue(terminated)
        self.assertEqual(info["accepted"], 1)
        self.assertEqual(env.graph.nodes["far_edge_0"]["cpu_used"], 2)

    def test_infeasible_placement_is_rejected(self):
        request = ServiceRequest(0, "far_edge_0", 10, 20, 1, 10.0, 4, "analytics")
        env = CloudEdgeEnv(requests=[request], seed=2)
        env.reset(seed=2)
        far_edge_action = env.compute_nodes.index("far_edge_0")
        _, reward, terminated, _, info = env.step(far_edge_action)
        self.assertTrue(terminated)
        self.assertEqual(reward, -1.5)
        self.assertEqual(info["invalid"], 1)
        self.assertEqual(info["reason"], "insufficient_cpu")

    def test_resources_are_released_after_service_duration(self):
        requests = [
            ServiceRequest(0, "far_edge_0", 2, 2, 1, 10.0, 2, "ar"),
            ServiceRequest(1, "far_edge_1", 2, 2, 1, 10.0, 4, "ar"),
        ]
        env = CloudEdgeEnv(requests=requests, seed=3)
        env.reset(seed=3)
        first_host = env.compute_nodes.index("far_edge_0")
        env.step(first_host)
        self.assertEqual(env.graph.nodes["far_edge_0"]["cpu_used"], 2)
        env.step(env.reject_action)
        self.assertEqual(env.graph.nodes["far_edge_0"]["cpu_used"], 0)

    def test_baselines_process_identical_request_suite(self):
        template = CloudEdgeEnv(num_requests=0)
        requests = ServiceGenerator(template.source_nodes, seed=7).generate(25)
        random_results = run_allocator(
            CloudEdgeEnv(requests=requests), RandomAllocator(seed=7), seed=7
        )
        greedy_results = run_allocator(
            CloudEdgeEnv(requests=requests), GreedyAllocator(), seed=7
        )
        for results in (random_results, greedy_results):
            self.assertEqual(results["accepted"] + results["rejected"], len(requests))
            self.assertGreaterEqual(results["acceptance_rate"], 0.0)
            self.assertLessEqual(results["acceptance_rate"], 1.0)
            self.assertIn("p95_latency", results)
            self.assertEqual(sum(results["placement_counts"].values()), results["accepted"])

    def test_reward_prioritizes_lower_latency(self):
        request = ServiceRequest(0, "far_edge_0", 2, 2, 1, 20.0, 4, "ar")
        local = CloudEdgeEnv(requests=[request], seed=2)
        local.reset(seed=2)
        _, local_reward, _, _, _ = local.step(local.compute_nodes.index("far_edge_0"))
        remote = CloudEdgeEnv(requests=[request], seed=2)
        remote.reset(seed=2)
        _, remote_reward, _, _, _ = remote.step(remote.compute_nodes.index("edge_0"))
        self.assertGreater(local_reward, remote_reward)

    def test_tail_latency_and_utilization_metrics_are_recorded(self):
        requests = [
            ServiceRequest(0, "far_edge_0", 2, 2, 1, 10.0, 4, "ar"),
            ServiceRequest(1, "far_edge_0", 2, 2, 1, 10.0, 4, "ar"),
        ]
        env = CloudEdgeEnv(requests=requests, seed=2)
        env.reset(seed=2)
        action = env.compute_nodes.index("far_edge_0")
        env.step(action)
        _, _, _, _, info = env.step(action)
        self.assertGreater(info["p95_latency"], 0.0)
        self.assertGreater(info["average_cpu_utilization"], 0.0)
        self.assertEqual(info["placement_counts"]["far_edge_0"], 2)

    def test_maskable_ppo_training_and_evaluation_smoke(self):
        model = train_centralized_ppo(
            total_timesteps=32,
            num_requests=8,
            seed=13,
            n_steps=16,
            batch_size=16,
            verbose=0,
        )
        results = run_ppo(CloudEdgeEnv(num_requests=10, seed=14), model, seed=14)
        self.assertEqual(results["invalid"], 0)
        self.assertEqual(results["accepted"] + results["rejected"], 10)

    def test_dashboard_trace_records_each_decision_and_final_state(self):
        trace = record_allocator_episode(
            CloudEdgeEnv(num_requests=3, seed=21), GreedyAllocator(), seed=21
        )
        self.assertEqual(len(trace["frames"]), 4)
        self.assertEqual(trace["frames"][0]["event"]["decision"], "reset")
        self.assertEqual(len(trace["frames"][-1]["nodes"]), 7)
        summary = trace["summary"]
        self.assertEqual(summary["accepted"] + summary["rejected"], 3)

    def test_failed_host_migrates_active_service_and_recovers(self):
        request = ServiceRequest(0, "far_edge_0", 2, 2, 1, 20.0, 5, "ar")
        env = CloudEdgeEnv(requests=[request], seed=2)
        env.reset(seed=2)
        env.step(env.compute_nodes.index("edge_0"))
        self.assertEqual(env.active_placements[0].host, "edge_0")
        self.assertTrue(env.fail_node("edge_0"))
        self.assertEqual(env.metrics["service_disruptions"], 1)
        self.assertEqual(env.metrics["successful_migrations"], 1)
        self.assertNotEqual(env.active_placements[0].host, "edge_0")
        self.assertTrue(env.recover_node("edge_0"))
        self.assertTrue(env.graph.nodes["edge_0"]["online"])

    def test_local_agent_observation_is_hop_limited(self):
        env = LocalAgentEnv(
            "far_edge_0", num_requests=3, seed=7, representation="graph", observation_hops=1
        )
        observation, _ = env.reset(seed=7)
        nodes = env.observation_builder.nodes
        self.assertEqual(observation["nodes"][nodes.index("edge_0"), -1], 1.0)
        self.assertEqual(observation["nodes"][nodes.index("cloud_0"), -1], 0.0)
        self.assertTrue(all(item.source == "far_edge_0" for item in env.env.requests))

    def test_graph_encoders_and_mappo_actor_respect_interfaces(self):
        env = LocalAgentEnv("far_edge_0", num_requests=2, seed=4, representation="graph")
        observation, _ = env.reset(seed=4)
        batched = {
            key: torch.as_tensor(value).unsqueeze(0) for key, value in observation.items()
        }
        for encoder_type in ("gcn", "gat", "graphsage"):
            encoder = CloudEdgeGraphEncoder(
                env.observation_space, encoder_type=encoder_type, hidden_channels=8
            )
            self.assertEqual(encoder(batched).shape, (1, encoder.features_dim))
        actor_critic = ActorCritic(10, 12, 4, hidden_dim=8)
        distribution = actor_critic.distribution(
            torch.zeros((1, 10)), torch.tensor([[True, False, True, False]])
        )
        self.assertLess(distribution.logits[0, 1].item(), -1e8)

    def test_graph_encoder_batch_keeps_scaled_topologies_separate(self):
        topology = partial(build_regional_topology, 2)
        env = LocalAgentEnv(
            "region_1_far_edge_0", num_requests=8, seed=4,
            representation="graph", topology_factory=topology,
        )
        first, _ = env.reset(seed=4)
        first_requests = env.env.requests
        second, _ = env.reset()
        self.assertEqual(len(env.env.nodes), 13)
        self.assertNotEqual(first_requests, env.env.requests)
        repeated, _ = env.reset(seed=4)
        self.assertEqual(first_requests, env.env.requests)
        for key in first:
            torch.testing.assert_close(torch.as_tensor(first[key]), torch.as_tensor(repeated[key]))
        for encoder_type in ("gcn", "gat", "graphsage"):
            encoder = CloudEdgeGraphEncoder(
                env.observation_space, encoder_type=encoder_type, hidden_channels=8,
                topology_factory=topology,
            )
            batch = {
                key: torch.stack((torch.as_tensor(first[key]), torch.as_tensor(second[key])))
                for key in first
            }
            individually = torch.cat([
                encoder({key: value[index:index + 1] for key, value in batch.items()})
                for index in range(2)
            ])
            torch.testing.assert_close(encoder(batch), individually)

    def test_global_mask_and_boundary_link_are_visible_to_actor(self):
        audit = inspect_information(partial(build_regional_topology, 2))
        self.assertTrue(audit["observation_identical"])
        self.assertTrue(audit["hidden_host_mask_before"])
        self.assertFalse(audit["hidden_host_mask_after"])
        self.assertTrue(audit["boundary_load_changes_observation"])


if __name__ == "__main__":
    unittest.main()
