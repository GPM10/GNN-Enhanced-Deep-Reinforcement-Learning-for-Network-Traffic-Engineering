"""Graph feature extractor used by GNN-assisted independent PPO policies."""

import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from .cloud_edge_env import build_default_topology


SUPPORTED_ENCODERS = ("gcn", "gat", "graphsage")


class CloudEdgeGraphEncoder(BaseFeaturesExtractor):
    def __init__(
        self, observation_space, encoder_type="gcn", hidden_channels=32,
        topology_factory=build_default_topology,
    ):
        request_dim = observation_space["request"].shape[0]
        context_dim = observation_space["context"].shape[0]
        super().__init__(
            observation_space,
            features_dim=2 * hidden_channels + request_dim + context_dim,
        )
        normalized = encoder_type.lower().replace("_", "").replace("-", "")
        aliases = {"gcn": "gcn", "gat": "gat", "sage": "graphsage", "graphsage": "graphsage"}
        if normalized not in aliases:
            raise ValueError(f"Unknown encoder '{encoder_type}'. Choose from {SUPPORTED_ENCODERS}.")
        self.encoder_type = aliases[normalized]
        input_channels = observation_space["nodes"].shape[-1]
        if self.encoder_type == "gcn":
            self.conv1 = GCNConv(input_channels, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, hidden_channels)
        elif self.encoder_type == "gat":
            self.conv1 = GATConv(input_channels, hidden_channels, heads=2, concat=False)
            self.conv2 = GATConv(hidden_channels, hidden_channels, heads=2, concat=False)
        else:
            self.conv1 = SAGEConv(input_channels, hidden_channels)
            self.conv2 = SAGEConv(hidden_channels, hidden_channels)

        topology = topology_factory()
        node_index = {node: index for index, node in enumerate(topology.nodes())}
        directed_edges = []
        for source, target in topology.edges():
            directed_edges.extend(
                [(node_index[source], node_index[target]), (node_index[target], node_index[source])]
            )
        self.register_buffer(
            "edge_index",
            torch.tensor(directed_edges, dtype=torch.long).t().contiguous(),
        )
        self.agent_node_indices = tuple(
            node_index[node]
            for node in topology.nodes()
            if topology.nodes[node]["node_type"] == "far_edge"
        )

    def forward(self, observations):
        nodes = observations["nodes"]
        context = observations["context"]
        batch_size, node_count, feature_count = nodes.shape
        offsets = torch.arange(batch_size, device=nodes.device) * node_count
        edges = self.edge_index.unsqueeze(0) + offsets[:, None, None]
        edges = edges.transpose(0, 1).reshape(2, -1)
        embeddings = torch.relu(self.conv1(nodes.reshape(-1, feature_count), edges))
        embeddings = torch.relu(self.conv2(embeddings, edges))
        embeddings = embeddings.reshape(batch_size, node_count, -1)
        agent_weights = context[:, :len(self.agent_node_indices)].unsqueeze(-1)
        agent_embedding = (embeddings[:, list(self.agent_node_indices)] * agent_weights).sum(dim=1)
        visibility = nodes[:, :, -1:]
        pooled = (embeddings * visibility).sum(dim=1) / visibility.sum(dim=1).clamp(min=1.0)
        return torch.cat((agent_embedding, pooled, observations["request"], context), dim=1)
