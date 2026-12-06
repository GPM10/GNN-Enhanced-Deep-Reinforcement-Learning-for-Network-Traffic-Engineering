"""Turn-based decentralized views for independent cloud-edge agents.

Each far-edge domain owns one policy. Requests are routed to the policy that owns
their source node. Policies receive only state propagated within a configurable
number of graph hops, while the simulator remains shared and resource-coupled.
"""

from typing import Optional

import gymnasium as gym
from gymnasium import spaces
import networkx as nx
import numpy as np

from .cloud_edge_env import CloudEdgeEnv, NODE_TYPES, SERVICE_TYPES, build_default_topology
from .service_generator import ServiceGenerator


NODE_FEATURES = 10
REQUEST_FEATURES = 5 + len(SERVICE_TYPES)


class DecentralizedObservation:
    def __init__(self, template: CloudEdgeEnv, observation_hops: int = 2):
        self.nodes = template.nodes
        self.source_nodes = template.source_nodes
        self.edges = template.edges
        self.observation_hops = observation_hops
        self.graph_space = spaces.Dict(
            {
                "nodes": spaces.Box(
                    0.0, 1.0, (len(self.nodes), NODE_FEATURES), dtype=np.float32
                ),
                "request": spaces.Box(
                    0.0, 1.0, (REQUEST_FEATURES,), dtype=np.float32
                ),
                "context": spaces.Box(
                    0.0,
                    1.0,
                    (len(self.source_nodes) + 2,),
                    dtype=np.float32,
                ),
            }
        )
        self.flat_space = spaces.flatten_space(self.graph_space)

    def graph_observation(self, env: CloudEdgeEnv, agent_id: str):
        visible = nx.single_source_shortest_path_length(
            env.graph, agent_id, cutoff=self.observation_hops
        )
        node_rows = []
        for node in self.nodes:
            data = env.graph.nodes[node]
            node_type = [float(data["node_type"] == kind) for kind in NODE_TYPES]
            if node not in visible:
                node_rows.append([0.0] * 6 + node_type + [0.0])
                continue
            incident = [env.graph[node][other] for other in env.graph.neighbors(node)]
            link_utilization = (
                np.mean([link["load"] / link["capacity"] for link in incident])
                if incident
                else 0.0
            )
            available_bandwidth = (
                np.mean(
                    [
                        (link["capacity"] - link["load"]) / link["capacity"]
                        for link in incident
                    ]
                )
                if incident
                else 0.0
            )
            queue = sum(item.host == node for item in env.active_placements)
            node_rows.append(
                [
                    1.0 - data["cpu_used"] / data["cpu_capacity"],
                    1.0 - data["ram_used"] / data["ram_capacity"],
                    float(np.clip(link_utilization, 0.0, 1.0)),
                    float(np.clip(available_bandwidth, 0.0, 1.0)),
                    min(queue / 10.0, 1.0),
                    float(data["online"]),
                    *node_type,
                    1.0,
                ]
            )

        request = env.current_request
        if request is None:
            request_features = [0.0] * REQUEST_FEATURES
        else:
            request_features = [
                min(request.cpu_required / 10.0, 1.0),
                min(request.ram_required / 20.0, 1.0),
                min(request.bandwidth_required / 5.0, 1.0),
                min(request.max_latency / 30.0, 1.0),
                min(request.duration / 10.0, 1.0),
                *[float(request.service_type == kind) for kind in SERVICE_TYPES],
            ]
        context = [
            *[float(agent_id == node) for node in self.source_nodes],
            min(env.request_index / max(len(env.requests), 1), 1.0),
            min(env.waits_for_current_request / max(env.max_waits, 1), 1.0),
        ]
        return {
            "nodes": np.asarray(node_rows, dtype=np.float32),
            "request": np.asarray(request_features, dtype=np.float32),
            "context": np.asarray(context, dtype=np.float32),
        }

    def observation(self, env, agent_id, representation="flat"):
        graph_observation = self.graph_observation(env, agent_id)
        if representation == "graph":
            return graph_observation
        if representation == "flat":
            return spaces.flatten(self.graph_space, graph_observation).astype(np.float32)
        raise ValueError("representation must be 'flat' or 'graph'")


class LocalAgentEnv(gym.Env):
    """Single-agent training view used by one policy in an IPPO ensemble."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        agent_id: str,
        num_requests: int = 50,
        seed: Optional[int] = None,
        representation: str = "flat",
        observation_hops: int = 2,
        failure_probability: float = 0.0,
        recovery_probability: float = 0.25,
        topology_factory=build_default_topology,
    ):
        super().__init__()
        self.topology_factory = topology_factory
        template = CloudEdgeEnv(num_requests=0, topology_factory=topology_factory)
        if agent_id not in template.source_nodes:
            raise ValueError(f"Unknown agent '{agent_id}'. Choose from {template.source_nodes}.")
        self.agent_id = agent_id
        self.num_requests = num_requests
        self.initial_seed = seed
        self.representation = representation
        self.failure_probability = failure_probability
        self.recovery_probability = recovery_probability
        self.observation_builder = DecentralizedObservation(template, observation_hops)
        self.observation_space = (
            self.observation_builder.graph_space
            if representation == "graph"
            else self.observation_builder.flat_space
        )
        self.action_space = template.action_space
        self.env = None

    def reset(self, seed=None, options=None):
        effective_seed = self.initial_seed if seed is None and self.env is None else seed
        super().reset(seed=effective_seed)
        request_seed = int(self.np_random.integers(0, 2**32 - 1))
        failure_seed = int(self.np_random.integers(0, 2**32 - 1))
        requests = ServiceGenerator((self.agent_id,), seed=request_seed).generate(
            self.num_requests
        )
        self.env = CloudEdgeEnv(
            requests=requests,
            seed=failure_seed,
            failure_probability=self.failure_probability,
            recovery_probability=self.recovery_probability,
            topology_factory=self.topology_factory,
        )
        _, info = self.env.reset(seed=failure_seed)
        return self._observation(), info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        return self._observation(), reward, terminated, truncated, info

    def _observation(self):
        return self.observation_builder.observation(
            self.env, self.agent_id, self.representation
        )

    def action_masks(self):
        return self.env.action_masks()

    @property
    def current_request(self):
        return self.env.current_request if self.env is not None else None


class MultiAgentCloudEdgeEnv(CloudEdgeEnv):
    """Shared simulator exposing turn-based observations keyed by source agent."""

    def __init__(self, *args, observation_hops=2, representation="flat", **kwargs):
        super().__init__(*args, **kwargs)
        self.representation = representation
        self.observation_builder = DecentralizedObservation(self, observation_hops)
        self.central_observation_space = self.observation_space
        self.observation_space = (
            self.observation_builder.graph_space
            if representation == "graph"
            else self.observation_builder.flat_space
        )

    @property
    def current_agent(self):
        return self.current_request.source if self.current_request else None

    def agent_observation(self, agent_id=None):
        selected = agent_id or self.current_agent
        if selected is None:
            selected = self.source_nodes[0]
        return self.observation_builder.observation(self, selected, self.representation)

    def reset(self, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        return self.agent_observation(), {**info, "current_agent": self.current_agent}

    def step(self, action):
        _, reward, terminated, truncated, info = super().step(action)
        return (
            self.agent_observation(),
            reward,
            terminated,
            truncated,
            {**info, "current_agent": self.current_agent},
        )
