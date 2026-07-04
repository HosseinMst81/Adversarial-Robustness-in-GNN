import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class LinkPredGNN(torch.nn.Module):
    """
    Standard GCN Encoder-Decoder for Link Prediction.
    """
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(LinkPredGNN, self).__init__()
        # Encoder: 2 layers of GCN
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def encode(self, x, edge_index):
        # Generate node embeddings
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index) ## The Output of this is literally outchannels, which is the embedding of each node in the graph. This is what we will use to predict links.
        return x

        # Calculate probability of a link using dot product
    def decode(self, z, edge_label_index):
        # What is happening in this function?
        src = z[edge_label_index[0]]
        dst = z[edge_label_index[1]]
        return (src * dst).sum(dim=-1)

    def forward(self, x, edge_index, edge_label_index):
        z = self.encode(x, edge_index)
        return self.decode(z, edge_label_index)