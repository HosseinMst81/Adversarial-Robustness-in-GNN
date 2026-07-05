import torch
import torch.nn.functional as F
from phase3_defense.gnn_guard import GNNGuardConv


class LinkPredGNNGuard(torch.nn.Module):
    """
    Link Prediction GNN with GNN-Guard Defense.
    
    Uses GNNGuardConv layers that adaptively weight edges based on
    feature similarity to reduce the impact of adversarial edges.
    """
    
    def __init__(self, in_channels, hidden_channels, out_channels, threshold=0.1):
        """
        Args:
            in_channels: Number of input features
            hidden_channels: Hidden layer dimension
            out_channels: Output embedding dimension
            threshold: Similarity threshold for GNN-Guard
        """
        super(LinkPredGNNGuard, self).__init__()
        
        # Encoder with GNN-Guard layers
        self.conv1 = GNNGuardConv(in_channels, hidden_channels, threshold=threshold)
        self.conv2 = GNNGuardConv(hidden_channels, out_channels, threshold=threshold)

    def encode(self, x, edge_index):
        """Generate node embeddings with GNN-Guard protection."""
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x

    def decode(self, z, edge_label_index):
        """Calculate link probability using dot product."""
        src = z[edge_label_index[0]]
        dst = z[edge_label_index[1]]
        return (src * dst).sum(dim=-1)

    def forward(self, x, edge_index, edge_label_index):
        """Complete forward pass."""
        z = self.encode(x, edge_index)
        return self.decode(z, edge_label_index)