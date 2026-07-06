import torch
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_scatter import scatter_add

class GNNGuardConv(MessagePassing):
    def __init__(self, in_channels, out_channels, threshold=0.1):
        super(GNNGuardConv, self).__init__(aggr='add')
        self.linear = torch.nn.Linear(in_channels, out_channels)
        self.threshold = threshold

    def compute_similarity(self, x_src, x_dst):
        """
        TODO 1: Compute cosine similarity between features of endpoints.
        High similarity indicates homophily (likely a legitimate edge).
        """
        return F.cosine_similarity(x_src, x_dst, dim=-1)

    
    def compute_edge_weight(self, similarity):
        """
        TODO 2: Assign weights based on threshold.
        Adversarial edges usually connect dissimilar nodes.
        """
        # Applying threshold: similarity if > threshold, else 0
        # ==== Method one ===
        weights = torch.where(similarity > self.threshold, similarity, torch.zeros_like(similarity))
        return weights
        # ==== Method two ===
        # edge_weight = torch.clamp(similarity / self.threshold, min=0.0, max=1.0)
        # return edge_weight
        
        

    def forward(self, x, edge_index):
        row, col = edge_index
        
        # 1. Compute similarity (as requested in doc)
        similarity = self.compute_similarity(x[row], x[col])
        
        # 2. Get weights based on similarity and threshold (as requested in doc)
        edge_weight = self.compute_edge_weight(similarity)
        
        # 3. Normalization to ensure stability (Professional addition)
        deg = scatter_add(edge_weight, row, dim=0, dim_size=x.size(0))
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm_weight = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

        return self.propagate(edge_index, x=x, edge_weight=norm_weight)

    def message(self, x_j, edge_weight):  # pyright: ignore[reportIncompatibleMethodOverride]
        return edge_weight.view(-1, 1) * x_j

    def update(self, aggr_out): # pyright: ignore[reportIncompatibleMethodOverride]
        return self.linear(aggr_out)

class GNNGuardModel(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, threshold=0.1):
        super(GNNGuardModel, self).__init__()
        self.conv1 = GNNGuardConv(in_channels, hidden_channels, threshold)
        self.conv2 = GNNGuardConv(hidden_channels, out_channels, threshold)

    def encode(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x

    def decode(self, z, edge_label_index):
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=-1)

    def forward(self, x, edge_index, edge_label_index):
        z = self.encode(x, edge_index)
        return self.decode(z, edge_label_index)