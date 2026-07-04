import torch
import torch.nn.functional as F
# Assuming you will run from the root project directory
from common.metrics import compute_metrics

def train_one_epoch(model, optimizer, data, device):
    model.train()
    optimizer.zero_grad()
    
    # Forward pass: Using 'edge_index' for graph structure and 'edge_label_index' for samples
    logits = model(data.x, data.edge_index, data.edge_label_index)
    
    # Binary Cross Entropy loss
    loss = F.binary_cross_entropy_with_logits(logits, data.edge_label)
    
    loss.backward()
    optimizer.step()
    return loss.item()

@torch.no_grad()
def evaluate_model(model, data, device):
    model.eval()
    logits = model(data.x, data.edge_index, data.edge_label_index)
    auc, ap = compute_metrics(logits, data.edge_label)
    return auc, ap