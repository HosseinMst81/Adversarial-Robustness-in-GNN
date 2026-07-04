import torch
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid


def _ensure_edge_labels(data, num_nodes):
    """
    Internal helper: Creates edge_label_index and edge_label if they don't exist.
    This is specifically required when add_negative_train_samples=False.
    """
    # If already exists (Val/Test usually have it), return immediately.
    if hasattr(data, 'edge_label_index') and data.edge_label_index is not None:
        return data

    pos_edge = data.edge_index
    num_pos = pos_edge.size(1)

    # Build a set of existing edges to avoid conflicts
    edge_set = set()
    for i in range(num_pos):
        u, v = pos_edge[0, i].item(), pos_edge[1, i].item()
        edge_set.add((u, v))
        edge_set.add((v, u))  # Graph is undirected

    # Generate negative edges (same count as positive for balance)
    neg_list = []
    # Simple and fast random generation for Cora/Citeseer sizes
    while len(neg_list) < num_pos:
        u = torch.randint(0, num_nodes, (1,)).item()
        v = torch.randint(0, num_nodes, (1,)).item()
        if u != v and (u, v) not in edge_set:
            neg_list.append((u, v))
            edge_set.add((u, v))

    neg_edge = torch.tensor(neg_list, dtype=torch.long).t().contiguous()

    # Concatenate positive and negative edges
    data.edge_label_index = torch.cat([pos_edge, neg_edge], dim=-1)
    data.edge_label = torch.cat([
        torch.ones(num_pos, dtype=torch.float),
        torch.zeros(num_pos, dtype=torch.float)
    ], dim=0)

    return data


def get_link_data(name='Cora', root='./data'):
    """
    Loads the dataset and applies RandomLinkSplit for link prediction.
    """
    dataset = Planetoid(root=root, name=name)
    data = dataset[0]
    print(f"data: {data}")  # Just for sanity check

    # Split: 5% Validation, 10% Test.
    # We keep add_negative_train_samples=False (as requested) and handle 
    # negative sampling gracefully inside the _ensure_edge_labels helper.
    transform = T.RandomLinkSplit(
        num_val=0.05,
        num_test=0.1,
        is_undirected=True,
        add_negative_train_samples=False,  # It should be false for our case.
        split_labels=True
    )
    train_data, val_data, test_data = transform(data)

    # Patch the datasets to ensure they have edge_label_index and edge_label.
    # This is idempotent: if they already have it, nothing changes.
    num_nodes = data.num_nodes
    train_data = _ensure_edge_labels(train_data, num_nodes)
    val_data = _ensure_edge_labels(val_data, num_nodes)
    test_data = _ensure_edge_labels(test_data, num_nodes)

    return dataset, (train_data, val_data, test_data)