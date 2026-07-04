import torch
import sys
import os

# Add root directory to path to allow imports from 'common'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from common.data_utils import get_link_data
from phase1_baseline.model import LinkPredGNN
from phase1_baseline.train import train_one_epoch, evaluate_model


def prepare_link_data(data, num_nodes):
    """
    Ensures the data object contains 'edge_label_index' and 'edge_label'.
    
    If the PyG version does not automatically generate these for the train split,
    this function manually creates them by combining positive edges (from edge_index)
    and randomly sampled negative edges (ensuring they are not already in the graph).
    
    Args:
        data (Data): The PyG data object (train/val/test).
        num_nodes (int): Total number of nodes in the graph.
        
    Returns:
        Data: The modified data object with edge_label_index and edge_label.
    """
    # If edge_label_index already exists, return the data as-is (compatibility fix)
    if hasattr(data, 'edge_label_index') and data.edge_label_index is not None:
        return data

    print("Manually creating 'edge_label_index' and 'edge_label'...")
    
    # 1. Positive edges (real links)
    pos_edge = data.edge_index  # shape: [2, num_pos]
    num_pos = pos_edge.size(1)

    # 2. Negative edges (fake links)
    # Check if the splitter already provided negative edges
    if hasattr(data, 'neg_edge_index') and data.neg_edge_index is not None:
        neg_edge = data.neg_edge_index
    else:
        # Otherwise, generate negative edges randomly
        print("   Randomly generating negative edges...")
        
        # Build a set of existing edges to avoid conflicts
        edge_set = set()
        for i in range(pos_edge.size(1)):
            u = pos_edge[0, i].item()
            v = pos_edge[1, i].item()
            edge_set.add((u, v))
            edge_set.add((v, u))  # Graph is undirected, so add both directions

        # Generate as many negative edges as positive edges (balanced dataset)
        num_neg = num_pos
        neg_list = []
        attempts = 0
        max_attempts = num_neg * 50  # Safety cap to prevent infinite loops
        
        while len(neg_list) < num_neg and attempts < max_attempts:
            u = torch.randint(0, num_nodes, (1,)).item()
            v = torch.randint(0, num_nodes, (1,)).item()
            if u != v and (u, v) not in edge_set:
                neg_list.append((u, v))
                edge_set.add((u, v))  # Add to set to prevent re-selection
            attempts += 1
        
        # Fallback: if we didn't reach the required count, fill randomly
        # (Conflict probability is extremely low in large graphs)
        while len(neg_list) < num_neg:
            u = torch.randint(0, num_nodes, (1,)).item()
            v = torch.randint(0, num_nodes, (1,)).item()
            if u != v:
                neg_list.append((u, v))
        
        neg_edge = torch.tensor(neg_list, dtype=torch.long).t().contiguous()
        # Ensure correct shape: [2, num_neg]
        if neg_edge.size(1) == 0:
            neg_edge = torch.randint(0, num_nodes, (2, num_neg))
    
    # 3. Concatenate positive and negative edges into one index tensor
    data.edge_label_index = torch.cat([pos_edge, neg_edge], dim=-1)
    
    # 4. Create corresponding labels (1 for positive, 0 for negative)
    data.edge_label = torch.cat([
        torch.ones(pos_edge.size(1), dtype=torch.float),
        torch.zeros(neg_edge.size(1), dtype=torch.float)
    ], dim=0)
    
    print(f"   Positive edges: {pos_edge.size(1)}")
    print(f"   Negative edges: {neg_edge.size(1)}")
    return data


def main():
    # 1. Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 2. Load Data (Cora)
    dataset, (train_data, val_data, test_data) = get_link_data(name='Cora')
    
    # 3. Prepare Data (Patch for older PyG versions or missing attributes)
    print("Preparing data for the model...")
    train_data = prepare_link_data(train_data, dataset[0].num_nodes)
    val_data = prepare_link_data(val_data, dataset[0].num_nodes)
    test_data = prepare_link_data(test_data, dataset[0].num_nodes)
    
    # Move data to the selected device (CPU/GPU)
    train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)
    
    # 4. Initialize Model & Optimizer
    model = LinkPredGNN(dataset.num_features, 128, 64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    # 5. Training Loop
    print("Starting Baseline Training on Cora...")
    for epoch in range(1, 101):
        loss = train_one_epoch(model, optimizer, train_data, device)
        
        # Evaluate on validation set every 10 epochs
        if epoch % 10 == 0:
            val_auc, val_ap = evaluate_model(model, val_data, device)
            print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}")
    
    # 6. Final Evaluation on Test Set
    test_auc, test_ap = evaluate_model(model, test_data, device)
    print("-" * 30)
    print(f"Final Results on Cora Test Set:")
    print(f"AUC: {test_auc:.4f}")
    print(f"AP:  {test_ap:.4f}")
    print("-" * 30)


if __name__ == "__main__":
    main()