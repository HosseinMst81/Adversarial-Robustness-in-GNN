import torch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from common.data_utils import get_link_data
from phase1_baseline.model import LinkPredGNN
from phase1_baseline.train import train_one_epoch, evaluate_model


def main(dataset_name='Cora'):
    """
    Train baseline model and save best checkpoint.
    
    Args:
        dataset_name: 'Cora' or 'Citeseer'
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Training on dataset: {dataset_name}")
    
    # Load dataset
    dataset, (train_data, val_data, test_data) = get_link_data(name=dataset_name)
    train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)
    
    # Initialize model
    model = LinkPredGNN(dataset.num_features, 128, 64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    # Training loop
    print(f"Starting Baseline Training on {dataset_name}...")
    best_val_auc = 0.0
    
    for epoch in range(1, 101):
        loss = train_one_epoch(model, optimizer, train_data, device)
        
        if epoch % 10 == 0:
            val_auc, val_ap = evaluate_model(model, val_data, device)
            print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}")
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                # Save in dataset-specific folder
                model_dir = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), 
                    '..', 
                    'models', 
                    dataset_name
                )
                os.makedirs(model_dir, exist_ok=True)
                model_path = os.path.join(model_dir, 'best_model.pt')
                torch.save(model.state_dict(), model_path)
                print(f"   >>> Best model saved with Val AUC: {val_auc:.4f}")
    
    # Final evaluation
    test_auc, test_ap = evaluate_model(model, test_data, device)
    print("-" * 30)
    print(f"Final Results on {dataset_name} Test Set:")
    print(f"AUC: {test_auc:.4f}")
    print(f"AP:  {test_ap:.4f}")
    print("-" * 30)
    
    return model, test_auc, test_ap


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Cora', choices=['Cora', 'Citeseer'])
    args = parser.parse_args()
    main(dataset_name=args.dataset)