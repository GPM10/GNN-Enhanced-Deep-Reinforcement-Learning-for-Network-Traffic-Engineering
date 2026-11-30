import networkx as nx
from network_env import NetworkEnvironment
from traffic_generator import TrafficGenerator
import numpy as np
import random

class BaselineRouting:
    def __init__(self, env: NetworkEnvironment, seed=None):
        self.env = env
        self.rng = random.Random(seed)

    def route_shortest_path(self, source, target):
        """
        Find shortest path using NetworkX.
        """
        try:
            path = nx.shortest_path(self.env.G, source=source, target=target, weight=None)  # Unweighted
            return path
        except nx.NetworkXNoPath:
            return None

    def simulate_traffic(self, flows, reset_loads=True):
        """
        Simulate traffic using shortest path routing.
        """
        if reset_loads:
            self.env.reset_loads()
        total_latency = 0
        successful_flows = 0
        for source, target, amount in flows:
            path = self.route_shortest_path(source, target)
            if path:
                self.env.add_traffic(path, amount)
                latency = self.env.get_latency(path)
                total_latency += latency * amount  # Weighted by amount
                successful_flows += 1
        return {
            'total_latency': total_latency,
            'successful_flows': successful_flows,
            'success_rate': successful_flows / len(flows) if flows else 0.0,
            'network_utilization': self.env.get_network_utilization(),
            'max_utilization': self.env.get_max_utilization()
        }

    def random_routing(self, source, target):
        """
        Return a randomized loop-free path using depth-first search.

        This intentionally ignores link weights, but unlike the previous
        placeholder it is a genuinely random routing baseline.
        """
        if source not in self.env.G or target not in self.env.G:
            return None

        stack = [(source, [source], {source})]
        while stack:
            node, path, visited = stack.pop()
            if node == target:
                return path
            neighbors = [neighbor for neighbor in self.env.G.neighbors(node) if neighbor not in visited]
            self.rng.shuffle(neighbors)
            for neighbor in neighbors:
                stack.append((neighbor, path + [neighbor], visited | {neighbor}))
        return None

    def simulate_random_traffic(self, flows):
        """
        Simulate with random routing.
        """
        self.env.reset_loads()
        total_latency = 0
        successful_flows = 0
        for source, target, amount in flows:
            path = self.random_routing(source, target)
            if path:
                self.env.add_traffic(path, amount)
                latency = self.env.get_latency(path)
                total_latency += latency * amount
                successful_flows += 1
        return {
            'total_latency': total_latency,
            'successful_flows': successful_flows,
            'success_rate': successful_flows / len(flows) if flows else 0.0,
            'network_utilization': self.env.get_network_utilization(),
            'max_utilization': self.env.get_max_utilization()
        }
