import torch
import torch.nn.functional as F


def adversarial_training_step(model, optimizer, train_data, attack_fn, 
                              adv_budget=10, adv_weight=0.5):
    """
    Single training step with adversarial training.
    
    In each step, we:
    1. Compute loss on clean (original) graph
    2. Generate a poisoned version of the graph using the attack function
    3. Compute loss on the poisoned graph
    4. Combine losses with a weighted average
    5. Backpropagate and update weights
    
    Args:
        model: The GNN model
        optimizer: PyTorch optimizer
        train_data: PyG Data object for training
        attack_fn: Function that generates poisoned edges
        adv_budget: Number of adversarial edges to add per step
        adv_weight: Weight for adversarial loss (0 to 1)
    
    Returns:
        float: Combined loss value
    """
    model.train()
    optimizer.zero_grad()
    
    # =============================================
    # 1. Loss on clean (original) graph
    # =============================================
    out_clean = model(
        train_data.x,
        train_data.edge_index,
        train_data.edge_label_index
    )
    loss_clean = F.binary_cross_entropy_with_logits(
        out_clean, 
        train_data.edge_label.float()
    )
    
    # =============================================
    # 2. Generate poisoned version of the graph
    # =============================================
    with torch.no_grad():
        # Attack the current model on the training graph
        # This generates adversarial edges to add
        poisoned_edges = attack_fn(
            model,
            train_data,
            budget=adv_budget
        )
        
        # Create perturbed edge_index (original + adversarial edges)
        if poisoned_edges is not None and poisoned_edges.size(1) > 0:
            perturbed_edge_index = torch.cat(
                [train_data.edge_index, poisoned_edges], 
                dim=-1
            )
        else:
            perturbed_edge_index = train_data.edge_index
    
    # =============================================
    # 3. Loss on poisoned graph
    # =============================================
    out_adv = model(
        train_data.x,
        perturbed_edge_index,  # Poisoned graph structure
        train_data.edge_label_index
    )
    loss_adv = F.binary_cross_entropy_with_logits(
        out_adv,
        train_data.edge_label.float()
    )
    
    # =============================================
    # 4. Combined loss with weighting
    # =============================================
    # Weighted sum: (1 - adv_weight) * clean_loss + adv_weight * adv_loss
    # This allows us to balance between clean performance and robustness
    loss = (1 - adv_weight) * loss_clean + adv_weight * loss_adv
    
    # =============================================
    # 5. Backpropagation and update
    # =============================================
    loss.backward()
    optimizer.step()
    
    return loss.item()


def train_with_adversarial_defense(model, optimizer, train_data, val_data, 
                                   attack_fn, epochs=200, adv_budget=10, 
                                   adv_weight=0.5, eval_every=10):
    """
    Complete training loop with adversarial defense.
    
    Args:
        model: The GNN model
        optimizer: PyTorch optimizer
        train_data: Training data
        val_data: Validation data
        attack_fn: Function that generates poisoned edges
        epochs: Number of training epochs
        adv_budget: Number of adversarial edges per step
        adv_weight: Weight for adversarial loss
        eval_every: Evaluate validation performance every N epochs
    
    Returns:
        dict: Training history with losses and validation metrics
    """
    device = train_data.x.device
    history = {
        'losses': [],
        'val_auc': [],
        'val_ap': []
    }
    
    # Import evaluation function from phase 1
    from phase1_baseline.train import evaluate_model
    
    print(f"[*] Starting Adversarial Training | Budget: {adv_budget} | Adv Weight: {adv_weight}")
    
    for epoch in range(1, epochs + 1):
        # One training step with adversarial defense
        loss = adversarial_training_step(
            model, optimizer, train_data, attack_fn,
            adv_budget=adv_budget, adv_weight=adv_weight
        )
        history['losses'].append(loss)
        
        # Periodic evaluation on validation set
        if epoch % eval_every == 0:
            val_auc, val_ap = evaluate_model(model, val_data, device)
            history['val_auc'].append(val_auc)
            history['val_ap'].append(val_ap)
            
            print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | "
                  f"Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}")
    
    return history


# =============================================
# Helper: Simplified attack function for adversarial training
# =============================================
def simple_greedy_attack_for_training(model, data, budget=10):
    """
    Simplified greedy attack for adversarial training.
    
    This is a lightweight version of the greedy attack that selects
    random candidate edges and picks the one that maximizes loss.
    Used specifically during adversarial training.
    """
    device = data.x.device
    num_nodes = data.x.size(0)
    perturbed_edge_index = data.edge_index.clone()
    
    # Build set of existing edges
    existing_edges = set()
    for i in range(data.edge_index.size(1)):
        u, v = data.edge_index[0, i].item(), data.edge_index[1, i].item()
        existing_edges.add(tuple(sorted((u, v))))
    
    # Sample candidates and evaluate
    num_candidates = min(200, num_nodes * num_nodes // 2)  # Reasonable limit
    candidates = []
    attempts = 0
    max_attempts = num_candidates * 50
    
    while len(candidates) < num_candidates and attempts < max_attempts:
        u = torch.randint(0, num_nodes, (1,)).item()
        v = torch.randint(0, num_nodes, (1,)).item()
        if u != v and tuple(sorted((u, v))) not in existing_edges:
            candidates.append((u, v))
            existing_edges.add(tuple(sorted((u, v))))  # Temporary add for uniqueness
        attempts += 1
    
    # Evaluate each candidate on the current graph
    best_edge = None
    best_score = -float('inf')
    
    model.eval()
    with torch.no_grad():
        for u, v in candidates:
            # Add candidate edge temporarily
            edge_to_add = torch.tensor([[u], [v]], device=device)
            test_edge_index = torch.cat([data.edge_index, edge_to_add], dim=-1)
            
            # Get predictions on training edges
            logits = model(data.x, test_edge_index, data.edge_label_index)
            labels = data.edge_label.float()
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            
            if loss.item() > best_score:
                best_score = loss.item()
                best_edge = (u, v)
    
    # If we found a good edge, return it
    if best_edge is not None:
        return torch.tensor([[best_edge[0]], [best_edge[1]]], device=device)
    
    # Fallback: random edge
    return torch.randint(0, num_nodes, (2, 1), device=device)