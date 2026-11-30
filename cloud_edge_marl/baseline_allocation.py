import random

from .cloud_edge_env import CloudEdgeEnv


class RandomAllocator:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def select_action(self, env: CloudEdgeEnv) -> int:
        mask = env.feasible_actions()
        feasible_hosts = [
            action for action in range(len(env.compute_nodes)) if mask[action]
        ]
        if not feasible_hosts:
            return env.reject_action
        return self.rng.choice(feasible_hosts)


class GreedyAllocator:
    """Choose the feasible host with the best latency/resource trade-off."""

    def select_action(self, env: CloudEdgeEnv) -> int:
        request = env.current_request
        if request is None:
            raise RuntimeError("No request is available for allocation.")

        candidates = []
        for action, host in enumerate(env.compute_nodes):
            feasible, _, _, latency = env.check_feasibility(request, host)
            if not feasible:
                continue
            data = env.graph.nodes[host]
            projected_cpu = (data["cpu_used"] + request.cpu_required) / data["cpu_capacity"]
            projected_ram = (data["ram_used"] + request.ram_required) / data["ram_capacity"]
            resource_pressure = 0.5 * (projected_cpu + projected_ram)
            normalized_latency = latency / max(request.max_latency, 1.0)
            score = normalized_latency + 0.25 * resource_pressure
            candidates.append((score, action))

        if not candidates:
            return env.reject_action
        return min(candidates)[1]
