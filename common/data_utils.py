import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid

def get_link_data(name='Cora', root='./data'):
    """
    Loads the dataset and applies RandomLinkSplit for link prediction.
    """
    dataset = Planetoid(root=root, name=name)
    data = dataset[0]
    print(f"data: {data}") # This is all of data, nodes, edges, features, labels, etc.
    # Professional split: 5% Val, 10% Test
    transform = T.RandomLinkSplit(
        num_val=0.05, 
        num_test=0.1, 
        is_undirected=True, 
        add_negative_train_samples=True, 
        split_labels=True
    )
    return dataset, transform(data)