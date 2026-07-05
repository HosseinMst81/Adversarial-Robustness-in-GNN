# /phase1_baseline/main.py
import torch
import sys
import os

# Add root directory to path to allow imports from 'common'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from common.data_utils import get_link_data
from phase1_baseline.model import LinkPredGNN
from phase1_baseline.train import train_one_epoch, evaluate_model


def main():
    # 1. Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 2. Load Data (Cora) - Now handles everything internally!
    dataset, (train_data, val_data, test_data) = get_link_data(name='Cora')
    
    # Move data to the selected device (CPU/GPU)
    train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)
    
    # 3. Initialize Model & Optimizer
    model = LinkPredGNN(dataset.num_features, 128, 64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    # 4. Training Loop
    print("Starting Baseline Training on Cora...")
    best_val_auc = 0.0  # for track best value of AUC
    
    for epoch in range(1, 101):
        loss = train_one_epoch(model, optimizer, train_data, device)
        
        if epoch % 10 == 0:
            val_auc, val_ap = evaluate_model(model, val_data, device)
            print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}")
            
            # save model on best value as best_model
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
                os.makedirs(model_dir, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(model_dir, 'best_model.pt'))
                print(f"   >>> Best model saved with Val AUC: {val_auc:.4f}")
        
    # 5. Final Evaluation on Test Set
    test_auc, test_ap = evaluate_model(model, test_data, device)
    print("-" * 30)
    print(f"Final Results on Cora Test Set:")
    print(f"AUC: {test_auc:.4f}")
    print(f"AP:  {test_ap:.4f}")
    print("-" * 30)


if __name__ == "__main__":
    main()