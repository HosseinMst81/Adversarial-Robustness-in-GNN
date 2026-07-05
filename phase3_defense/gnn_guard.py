import torch
import torch.nn.functional as F
from torch import nn


class GNNGuardConv(nn.Module):
    """
    GNNGuard Convolutional Layer - Manual Implementation.
    
    This layer computes cosine similarity between connected nodes and
    assigns lower weights to edges connecting dissimilar nodes (likely adversarial).
    
    Reference: "GNNGuard: Defending Graph Neural Networks against Adversarial Attacks"
    """
    
    def __init__(self, in_channels, out_channels, threshold=0.1):
        """
        Args:
            in_channels: Number of input features per node
            out_channels: Number of output features per node
            threshold: Similarity threshold below which edges are penalized
        """
        super(GNNGuardConv, self).__init__()
        self.linear = torch.nn.Linear(in_channels, out_channels)
        self.threshold = threshold

    def forward(self, x, edge_index):
        """
        Forward pass with edge weighting based on feature similarity.
        
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
        
        Returns:
            Updated node features [num_nodes, out_channels]
        """
        row, col = edge_index  # row: source nodes, col: destination nodes
        
        # 1. Compute cosine similarity between features of connected nodes
        similarity = self.compute_similarity(x[row], x[col])
        
        # 2. Compute edge weights based on similarity threshold
        edge_weight = self.compute_edge_weight(similarity)
        
        # 3. Message: weight * feature of destination node (x[col])
        # Shape: [num_edges, in_channels]
        weighted_messages = edge_weight.view(-1, 1) * x[col]
        
        # 4. Aggregate: sum messages for each source node (row)
        # Shape: [num_nodes, in_channels]
        aggr_out = torch.zeros(x.size(0), x.size(1), device=x.device)
        aggr_out.index_add_(0, row, weighted_messages)
        
        # 5. Update: linear transformation
        # Shape: [num_nodes, out_channels]
        return self.linear(aggr_out)

    def compute_similarity(self, x_src, x_dst):
        """
        Computes cosine similarity between source and destination node features.
        
        Cosine similarity = (A · B) / (||A|| * ||B||)
        Range: [-1, 1] where 1 = identical, 0 = orthogonal, -1 = opposite
        """
        # Normalize features to unit vectors (L2 norm = 1)
        src_norm = F.normalize(x_src, p=2, dim=-1)
        dst_norm = F.normalize(x_dst, p=2, dim=-1)
        
        # Dot product = cosine similarity (since features are normalized)
        similarity = (src_norm * dst_norm).sum(dim=-1)
        return similarity

    def compute_edge_weight(self, similarity):
        """
        Computes edge weights based on similarity scores.
        
        Edges with similarity below threshold receive low weight (or zero).
        """
        # Linear weighting: edges with high similarity keep full weight
        # Edges with low similarity get proportionally reduced weight
        edge_weight = torch.clamp(similarity / self.threshold, min=0.0, max=1.0)
        return edge_weight