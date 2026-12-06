from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple, Any

import gymnasium as gym
from gymnasium import spaces
import networkx as nx
import numpy as np

from .service_generator import SERVICE_PROFILES, ServiceGenerator, ServiceRequest, clone_requests


NODE_TYPES = ("far_edge", "edge", "cloud")
SERVICE_TYPES = tuple(SERVICE_PROFILES)


def build_default_topology() -> nx.Graph:
    graph = nx.Graph()
    node_specs = {
        "far_edge_0": ("far_edge", 4, 8, 1.0),
        "far_edge_1": ("far_edge", 4, 8, 1.0),
        "far_edge_2": ("far_edge", 4, 8, 1.0),
        "far_edge_3": ("far_edge", 4, 8, 1.0),
        "edge_0": ("edge", 16, 32, 2.0),
        "edge_1": ("edge", 16, 32, 2.0),
        "cloud_0": ("cloud", 64, 128, 3.0),
    }
    for node, (node_type, cpu, ram, processing_latency) in node_specs.items():
        graph.add_node(
            node,
            node_type=node_type,
            cpu_capacity=cpu,
            cpu_used=0,
            ram_capacity=ram,
            ram_used=0,
            processing_latency=processing_latency,
            online=True,
        )

    links = (
        ("far_edge_0", "edge_0", 12, 2.0),
        ("far_edge_1", "edge_0", 12, 2.0),
        ("far_edge_2", "edge_1", 12, 2.0),
        ("far_edge_3", "edge_1", 12, 2.0),
        ("edge_0", "edge_1", 24, 4.0),
        ("edge_0", "cloud_0", 40, 8.0),
        ("edge_1", "cloud_0", 40, 8.0),
    )
    for source, target, capacity, latency in links:
        graph.add_edge(
            source,
            target,
            capacity=capacity,
            load=0,
            base_latency=latency,
        )
    return graph


@dataclass
class ActivePlacement:
    request: ServiceRequest
    host: str
    path: Tuple[str, ...]
    finish_time: int
    latency: float


class CloudEdgeEnv(gym.Env):
    """Centralized service-placement environment used as the V2 foundation."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        num_requests: int = 50,
        seed: Optional[int] = None,
        requests: Optional[Iterable[ServiceRequest]] = None,
        max_waits: int = 2,
        failure_probability: float = 0.0,
        recovery_probability: float = 0.25,
        enable_migration: bool = True,
        topology_factory=build_default_topology,
    ):
        super().__init__()
        self.initial_seed = seed
        self._has_reset = False
        self.num_requests = num_requests
        self.fixed_requests = clone_requests(requests) if requests is not None else None
        self.max_waits = max_waits
        self.failure_probability = float(failure_probability)
        self.recovery_probability = float(recovery_probability)
        self.enable_migration = enable_migration
        self.topology_factory = topology_factory
        self.graph = self.topology_factory()
        self.nodes = tuple(self.graph.nodes())
        self.compute_nodes = tuple(
            node for node in self.nodes if self.graph.nodes[node]["cpu_capacity"] > 0
        )
        self.source_nodes = tuple(
            node for node in self.nodes if self.graph.nodes[node]["node_type"] == "far_edge"
        )
        self.edges = tuple(self.graph.edges())
        self.node_to_index = {node: index for index, node in enumerate(self.nodes)}

        self.wait_action = len(self.compute_nodes)
        self.reject_action = self.wait_action + 1
        self.action_space = spaces.Discrete(len(self.compute_nodes) + 2)

        node_feature_count = len(self.nodes) * (3 + len(NODE_TYPES))
        link_feature_count = len(self.edges)
        request_feature_count = len(self.nodes) + 5 + len(SERVICE_TYPES)
        global_feature_count = 2  # episode progress and current-request wait fraction
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(
                node_feature_count
                + link_feature_count
                + request_feature_count
                + global_feature_count,
            ),
            dtype=np.float32,
        )

        self.requests: List[ServiceRequest] = []
        self.request_index = 0
        self.time = 0
        self.waits_for_current_request = 0
        self.active_placements: List[ActivePlacement] = []
        self.metrics: Dict[str, Any] = {}

    @property
    def current_request(self) -> Optional[ServiceRequest]:
        if self.request_index >= len(self.requests):
            return None
        return self.requests[self.request_index]

    def reset(self, seed=None, options=None):
        effective_seed = self.initial_seed if seed is None and not self._has_reset else seed
        super().reset(seed=effective_seed)
        self._has_reset = True
        self.graph = self.topology_factory()
        self.time = 0
        self.request_index = 0
        self.waits_for_current_request = 0
        self.active_placements = []
        self.metrics = {
            "accepted": 0,
            "rejected": 0,
            "invalid": 0,
            "waits": 0,
            "total_latency": 0.0,
            "latencies": [],
            "sla_margins": [],
            "placement_counts": {node: 0 for node in self.compute_nodes},
            "utilization_samples": 0,
            "cpu_utilization_sum": 0.0,
            "ram_utilization_sum": 0.0,
            "link_utilization_sum": 0.0,
            "peak_cpu_utilization": 0.0,
            "peak_ram_utilization": 0.0,
            "peak_link_utilization": 0.0,
            "node_failures": 0,
            "node_recoveries": 0,
            "service_disruptions": 0,
            "successful_migrations": 0,
            "dropped_services": 0,
            "migration_latency": 0.0,
        }

        options = options or {}
        supplied_requests = options.get("requests")
        if supplied_requests is not None:
            self.requests = clone_requests(supplied_requests)
        elif self.fixed_requests is not None:
            self.requests = clone_requests(self.fixed_requests)
        else:
            generator_seed = int(self.np_random.integers(0, 2**32 - 1))
            self.requests = ServiceGenerator(self.source_nodes, seed=generator_seed).generate(
                self.num_requests
            )
        return self._get_observation(), self._get_info()

    def step(self, action):
        request = self.current_request
        if request is None:
            raise RuntimeError("step() called after the episode finished; call reset().")
        action = int(action)

        if action == self.wait_action:
            reward, details = self._wait()
        elif action == self.reject_action:
            self.metrics["rejected"] += 1
            reward, details = -1.0, {"decision": "reject"}
            self._advance_request()
        elif 0 <= action < len(self.compute_nodes):
            reward, details = self._place(request, self.compute_nodes[action])
            self._advance_request()
        else:
            raise ValueError(f"Action {action} is outside the action space.")

        self._record_utilization()
        terminated = self.current_request is None
        return self._get_observation(), float(reward), terminated, False, {
            **self._get_info(),
            **details,
        }

    def _wait(self):
        self.metrics["waits"] += 1
        self.waits_for_current_request += 1
        self._advance_time()
        if self.waits_for_current_request >= self.max_waits:
            self.metrics["rejected"] += 1
            self._advance_request(advance_time=False)
            return -1.0, {"decision": "forced_reject", "reason": "wait_limit"}
        return -0.05, {"decision": "wait"}

    def _place(self, request: ServiceRequest, host: str):
        feasible, reason, path, latency = self.check_feasibility(request, host)
        if not feasible:
            self.metrics["invalid"] += 1
            self.metrics["rejected"] += 1
            return -1.5, {"decision": "invalid", "host": host, "reason": reason}

        self.active_placements.append(
            self._reserve_placement(
                request, host, path, self.time + request.duration, latency
            )
        )
        self.metrics["accepted"] += 1
        self.metrics["total_latency"] += latency
        self.metrics["latencies"].append(latency)
        self.metrics["sla_margins"].append(
            (request.max_latency - latency) / max(request.max_latency, 1.0)
        )
        self.metrics["placement_counts"][host] += 1
        latency_ratio = latency / max(request.max_latency, 1.0)
        reward = 2.0 - latency_ratio
        return reward, {"decision": "accept", "host": host, "latency": latency, "path": path}

    def check_feasibility(self, request: ServiceRequest, host: str):
        if host not in self.compute_nodes:
            return False, "unknown_host", [], 0.0
        host_data = self.graph.nodes[host]
        if not host_data["online"]:
            return False, "host_offline", [], 0.0
        if host_data["cpu_capacity"] - host_data["cpu_used"] < request.cpu_required:
            return False, "insufficient_cpu", [], 0.0
        if host_data["ram_capacity"] - host_data["ram_used"] < request.ram_required:
            return False, "insufficient_ram", [], 0.0

        online_nodes = [
            node for node in self.nodes if self.graph.nodes[node]["online"]
        ]
        if request.source not in online_nodes:
            return False, "source_offline", [], 0.0
        online_graph = self.graph.subgraph(online_nodes)
        try:
            path = nx.shortest_path(
                online_graph,
                request.source,
                host,
                weight=lambda u, v, data: data["base_latency"]
                * (1.0 + data["load"] / data["capacity"]),
            )
        except nx.NetworkXNoPath:
            return False, "no_path", [], 0.0

        latency = host_data["processing_latency"]
        for source, target in zip(path, path[1:]):
            edge = self.graph[source][target]
            projected_load = edge["load"] + request.bandwidth_required
            if projected_load > edge["capacity"]:
                return False, "insufficient_bandwidth", path, 0.0
            latency += edge["base_latency"] * (1.0 + projected_load / edge["capacity"])
        if latency > request.max_latency:
            return False, "latency_sla", path, latency
        return True, "feasible", path, latency

    def feasible_actions(self) -> np.ndarray:
        mask = np.zeros(self.action_space.n, dtype=bool)
        request = self.current_request
        if request is None:
            return mask
        for action, host in enumerate(self.compute_nodes):
            mask[action] = self.check_feasibility(request, host)[0]
        mask[self.wait_action] = self.waits_for_current_request < self.max_waits
        mask[self.reject_action] = True
        return mask

    def action_masks(self) -> np.ndarray:
        """Action-mask interface consumed by sb3-contrib MaskablePPO."""
        return self.feasible_actions()

    def _advance_request(self, advance_time=True):
        self.request_index += 1
        self.waits_for_current_request = 0
        if advance_time:
            self._advance_time()

    def _advance_time(self):
        self.time += 1
        expired = [item for item in self.active_placements if item.finish_time <= self.time]
        for placement in expired:
            self._release_placement(placement)
        self._update_node_availability()

    def _reserve_placement(self, request, host, path, finish_time, latency):
        node = self.graph.nodes[host]
        node["cpu_used"] += request.cpu_required
        node["ram_used"] += request.ram_required
        for source, target in zip(path, path[1:]):
            self.graph[source][target]["load"] += request.bandwidth_required
        return ActivePlacement(
            request=request,
            host=host,
            path=tuple(path),
            finish_time=finish_time,
            latency=latency,
        )

    def _release_placement(self, placement):
        node = self.graph.nodes[placement.host]
        node["cpu_used"] = max(0, node["cpu_used"] - placement.request.cpu_required)
        node["ram_used"] = max(0, node["ram_used"] - placement.request.ram_required)
        for source, target in zip(placement.path, placement.path[1:]):
            edge = self.graph[source][target]
            edge["load"] = max(0, edge["load"] - placement.request.bandwidth_required)
        if placement in self.active_placements:
            self.active_placements.remove(placement)

    def _update_node_availability(self):
        if self.failure_probability <= 0.0 and self.recovery_probability <= 0.0:
            return
        failed_now = []
        for node in self.compute_nodes:
            data = self.graph.nodes[node]
            if not data["online"]:
                if self.np_random.random() < self.recovery_probability:
                    self.recover_node(node)
            elif (
                data["node_type"] != "cloud"
                and self.np_random.random() < self.failure_probability
            ):
                failed_now.append(node)
        for node in failed_now:
            self.graph.nodes[node]["online"] = False
            self.metrics["node_failures"] += 1
        for node in failed_now:
            self._recover_services_from(node)

    def fail_node(self, node):
        """Fail a node immediately and recover or drop its hosted services."""
        if node not in self.graph:
            raise ValueError(f"Unknown node: {node}")
        if not self.graph.nodes[node]["online"]:
            return False
        self.graph.nodes[node]["online"] = False
        self.metrics["node_failures"] += 1
        self._recover_services_from(node)
        return True

    def recover_node(self, node):
        """Bring a failed node back online."""
        if node not in self.graph:
            raise ValueError(f"Unknown node: {node}")
        if self.graph.nodes[node]["online"]:
            return False
        self.graph.nodes[node]["online"] = True
        self.metrics["node_recoveries"] += 1
        return True

    def _recover_services_from(self, failed_host):
        disrupted = [
            placement
            for placement in list(self.active_placements)
            if placement.host == failed_host
        ]
        for placement in disrupted:
            self.metrics["service_disruptions"] += 1
            self._release_placement(placement)
            if not self.enable_migration:
                self.metrics["dropped_services"] += 1
                continue
            candidates = []
            for host in self.compute_nodes:
                feasible, _, path, latency = self.check_feasibility(
                    placement.request, host
                )
                if feasible:
                    candidates.append((latency, host, path))
            if not candidates:
                self.metrics["dropped_services"] += 1
                continue
            latency, host, path = min(candidates)
            remaining_duration = max(1, placement.finish_time - self.time)
            migrated = self._reserve_placement(
                placement.request,
                host,
                path,
                self.time + remaining_duration,
                latency,
            )
            self.active_placements.append(migrated)
            self.metrics["successful_migrations"] += 1
            self.metrics["migration_latency"] += latency + 1.0

    def _record_utilization(self):
        total_cpu = sum(self.graph.nodes[node]["cpu_capacity"] for node in self.compute_nodes)
        used_cpu = sum(self.graph.nodes[node]["cpu_used"] for node in self.compute_nodes)
        total_ram = sum(self.graph.nodes[node]["ram_capacity"] for node in self.compute_nodes)
        used_ram = sum(self.graph.nodes[node]["ram_used"] for node in self.compute_nodes)
        total_bandwidth = sum(self.graph[u][v]["capacity"] for u, v in self.edges)
        used_bandwidth = sum(self.graph[u][v]["load"] for u, v in self.edges)
        cpu_utilization = used_cpu / total_cpu if total_cpu else 0.0
        ram_utilization = used_ram / total_ram if total_ram else 0.0
        link_utilization = used_bandwidth / total_bandwidth if total_bandwidth else 0.0

        self.metrics["utilization_samples"] += 1
        self.metrics["cpu_utilization_sum"] += cpu_utilization
        self.metrics["ram_utilization_sum"] += ram_utilization
        self.metrics["link_utilization_sum"] += link_utilization
        self.metrics["peak_cpu_utilization"] = max(
            self.metrics["peak_cpu_utilization"], cpu_utilization
        )
        self.metrics["peak_ram_utilization"] = max(
            self.metrics["peak_ram_utilization"], ram_utilization
        )
        self.metrics["peak_link_utilization"] = max(
            self.metrics["peak_link_utilization"], link_utilization
        )

    def _get_observation(self):
        node_features = []
        for node in self.nodes:
            data = self.graph.nodes[node]
            node_type = [float(data["node_type"] == item) for item in NODE_TYPES]
            node_features.extend(
                [
                    1.0 - data["cpu_used"] / data["cpu_capacity"],
                    1.0 - data["ram_used"] / data["ram_capacity"],
                    float(data["online"]),
                    *node_type,
                ]
            )
        link_features = [
            self.graph[source][target]["load"] / self.graph[source][target]["capacity"]
            for source, target in self.edges
        ]
        request_features = self._request_features(self.current_request)
        episode_progress = self.request_index / max(len(self.requests), 1)
        wait_fraction = self.waits_for_current_request / max(self.max_waits, 1)
        global_features = [min(episode_progress, 1.0), min(wait_fraction, 1.0)]
        return np.asarray(
            node_features + link_features + request_features + global_features,
            dtype=np.float32,
        )

    def _request_features(self, request: Optional[ServiceRequest]):
        if request is None:
            return [0.0] * (len(self.nodes) + 5 + len(SERVICE_TYPES))
        source_encoding = [float(node == request.source) for node in self.nodes]
        type_encoding = [float(item == request.service_type) for item in SERVICE_TYPES]
        numeric = [
            min(request.cpu_required / 10.0, 1.0),
            min(request.ram_required / 20.0, 1.0),
            min(request.bandwidth_required / 5.0, 1.0),
            min(request.max_latency / 30.0, 1.0),
            min(request.duration / 10.0, 1.0),
        ]
        return source_encoding + numeric + type_encoding

    def _get_info(self):
        processed = self.metrics.get("accepted", 0) + self.metrics.get("rejected", 0)
        accepted = self.metrics.get("accepted", 0)
        average_latency = self.metrics.get("total_latency", 0.0) / accepted if accepted else 0.0
        latencies = np.asarray(self.metrics.get("latencies", []), dtype=float)
        sla_margins = np.asarray(self.metrics.get("sla_margins", []), dtype=float)
        samples = self.metrics.get("utilization_samples", 0)
        return {
            "time": self.time,
            "request_index": self.request_index,
            "accepted": accepted,
            "rejected": self.metrics.get("rejected", 0),
            "invalid": self.metrics.get("invalid", 0),
            "waits": self.metrics.get("waits", 0),
            "acceptance_rate": accepted / processed if processed else 0.0,
            "average_latency": average_latency,
            "p50_latency": float(np.percentile(latencies, 50)) if latencies.size else 0.0,
            "p95_latency": float(np.percentile(latencies, 95)) if latencies.size else 0.0,
            "average_sla_margin": float(np.mean(sla_margins)) if sla_margins.size else 0.0,
            "placement_counts": dict(self.metrics.get("placement_counts", {})),
            "average_cpu_utilization": self.metrics.get("cpu_utilization_sum", 0.0) / samples if samples else 0.0,
            "average_ram_utilization": self.metrics.get("ram_utilization_sum", 0.0) / samples if samples else 0.0,
            "average_link_utilization": self.metrics.get("link_utilization_sum", 0.0) / samples if samples else 0.0,
            "peak_cpu_utilization": self.metrics.get("peak_cpu_utilization", 0.0),
            "peak_ram_utilization": self.metrics.get("peak_ram_utilization", 0.0),
            "peak_link_utilization": self.metrics.get("peak_link_utilization", 0.0),
            "node_failures": self.metrics.get("node_failures", 0),
            "node_recoveries": self.metrics.get("node_recoveries", 0),
            "service_disruptions": self.metrics.get("service_disruptions", 0),
            "successful_migrations": self.metrics.get("successful_migrations", 0),
            "dropped_services": self.metrics.get("dropped_services", 0),
            "migration_success_rate": (
                self.metrics.get("successful_migrations", 0)
                / self.metrics.get("service_disruptions", 1)
                if self.metrics.get("service_disruptions", 0)
                else 0.0
            ),
            "average_migration_latency": (
                self.metrics.get("migration_latency", 0.0)
                / self.metrics.get("successful_migrations", 1)
                if self.metrics.get("successful_migrations", 0)
                else 0.0
            ),
            "action_mask": self.feasible_actions(),
        }
