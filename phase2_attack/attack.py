import torch
import random
import numpy as np
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

def random_attack(edge_index, num_nodes, budget, seed=42):
    """Adds random edges that do not exist in the current graph."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    existing_edges = set()
    for i in range(edge_index.size(1)):
        u, v = edge_index[0, i].item(), edge_index[1, i].item()
        existing_edges.add(tuple(sorted((u, v))))
    
    new_edges = []
    while len(new_edges) < budget:
        u, v = random.randint(0, num_nodes - 1), random.randint(0, num_nodes - 1)
        if u != v and tuple(sorted((u, v))) not in existing_edges:
            new_edges.append([u, v])
            existing_edges.add(tuple(sorted((u, v))))
            
    return torch.tensor(new_edges, dtype=torch.long).t().contiguous()

def compute_attack_score(model, x, current_edge_index, candidate_edge, target_edges):
    """Calculates Binary Cross Entropy loss on target edges to measure attack impact."""
    model.eval()
    device = x.device
    u, v = candidate_edge
    
    edge_to_add = torch.tensor([[u], [v]], device=device)
    perturbed_edge_index = torch.cat([current_edge_index, edge_to_add], dim=-1)
    
    with torch.no_grad():
        logits = model(x, perturbed_edge_index, target_edges)
        loss = F.binary_cross_entropy_with_logits(
            logits, torch.ones(target_edges.size(1), device=device)
        )
    return loss.item()

def greedy_attack(model, data, target_edges, budget, num_candidates=500):
    """Iterative greedy edge addition to maximize prediction error."""
    device = data.x.device
    perturbed_edge_index = data.edge_index.clone()
    num_nodes = data.x.size(0)
    
    existing_edges = set()
    for i in range(perturbed_edge_index.size(1)):
        u, v = perturbed_edge_index[0, i].item(), perturbed_edge_index[1, i].item()
        existing_edges.add(tuple(sorted((u, v))))

    print(f"[*] Starting Greedy Attack | Budget: {budget} | Candidates: {num_candidates}")
    
    for step in range(budget):
        best_score = -1.0
        best_edge = None
        
        candidates = []
        while len(candidates) < num_candidates:
            u, v = np.random.randint(0, num_nodes, size=2)
            if u != v and tuple(sorted((u, v))) not in existing_edges:
                candidates.append((u, v))
        
        for cand in candidates:
            score = compute_attack_score(model, data.x, perturbed_edge_index, cand, target_edges)
            if score > best_score:
                best_score = score
                best_edge = cand
        
        if best_edge:
            u, v = best_edge
            new_edge = torch.tensor([[u], [v]], device=device)
            perturbed_edge_index = torch.cat([perturbed_edge_index, new_edge], dim=-1)
            existing_edges.add(tuple(sorted(best_edge)))
            
        if (step + 1) % 10 == 0 or step == budget - 1:
            print(f"    - Step {step+1}/{budget} finished.")
            
    return perturbed_edge_index

def compute_degree_stats(edge_index, num_nodes):
    """Calculates the degree of each node in the graph."""
    row, col = edge_index
    deg = torch.zeros(num_nodes, dtype=torch.float)
    deg.scatter_add_(0, row, torch.ones(row.size(0)))
    return deg

def evaluate_attack(model, data, perturbed_edge_index, target_edges_label_index):
    """Compares model performance on clean vs perturbed graph."""
    model.eval()
    device = data.x.device
    labels = data.edge_label.cpu().numpy()
    
    # 1. Clean Graph Evaluation
    with torch.no_grad():
        logits_clean = model(data.x, data.edge_index, target_edges_label_index)
        probs_clean = logits_clean.sigmoid().cpu().numpy()
    
    auc_clean = roc_auc_score(labels, probs_clean)
    ap_clean = average_precision_score(labels, probs_clean)
    
    # 2. Perturbed Graph Evaluation
    with torch.no_grad():
        logits_adv = model(data.x, perturbed_edge_index, target_edges_label_index)
        probs_adv = logits_adv.sigmoid().cpu().numpy()
        
    auc_adv = roc_auc_score(labels, probs_adv)
    ap_adv = average_precision_score(labels, probs_adv)
    
    return {
        'auc_clean': auc_clean, 'ap_clean': ap_clean,
        'auc_attacked': auc_adv, 'ap_attacked': ap_adv,
        'asr': (auc_clean - auc_adv) / auc_clean # Attack Success Rate
    }

def compute_unnoticeability_metric(original_edge_index, perturbed_edge_index, num_nodes):
    """Quantifies how unnoticeable the attack is using Degree Distribution KL-Divergence."""
    deg_orig = compute_degree_stats(original_edge_index, num_nodes)
    deg_pert = compute_degree_stats(perturbed_edge_index, num_nodes)
    
    # Create probability distributions of degrees
    def get_dist(deg):
        counts = torch.histc(deg, bins=50, min=0, max=100)
        return (counts + 1e-9) / (counts.sum() + 1e-9) # Add epsilon to avoid log(0)
    
    p = get_dist(deg_orig)
    q = get_dist(deg_pert)
    
    kl_div = (p * torch.log(p / q)).sum().item()
    deg_change = (deg_pert.mean() - deg_orig.mean()) / deg_orig.mean()
    
    return {'kl_divergence': kl_div, 'avg_degree_change_pct': deg_change.item() * 100}