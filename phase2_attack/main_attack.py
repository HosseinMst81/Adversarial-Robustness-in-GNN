import torch
import sys
import os

# Set path for modular imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from common.data_utils import get_link_data
from phase1_baseline.model import LinkPredGNN
from phase2_attack.attack import (
    random_attack, 
    greedy_attack, 
    evaluate_attack,
    compute_unnoticeability_metric,
    compute_degree_stats
)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Project Environment: {device}")
    
    # 1. Load Data
    dataset, (train_data, val_data, test_data) = get_link_data(name='Cora')
    train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)
    
    # 2. Load Model
    model = LinkPredGNN(dataset.num_features, 128, 64).to(device)
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pt')
    
    if not os.path.exists(model_path):
        print("[!] Phase 1 model missing. Run Phase 1 first.")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    print("[+] Model loaded successfully.")
    
    # 3. Setup Budget (5%)
    budget = int(train_data.edge_index.size(1) * 0.05)
    
    # --- Execute Random Attack ---
    print("\n--- [1] Random Attack ---")
    rand_added = random_attack(train_data.edge_index, dataset[0].num_nodes, budget).to(device)
    perturbed_rand = torch.cat([test_data.edge_index, rand_added], dim=-1)
    res_rand = evaluate_attack(model, test_data, perturbed_rand, test_data.edge_label_index)
    print(f"Random ASR: {res_rand['asr']:.4%}")

    # --- Execute Greedy Attack ---
    print("\n--- [2] Greedy Attack ---")
    # For performance, we attack based on a subset of labels
    perturbed_greedy = greedy_attack(model, test_data, test_data.edge_label_index[:, :500], budget, num_candidates=100)
    res_greedy = evaluate_attack(model, test_data, perturbed_greedy, test_data.edge_label_index)
    print(f"Greedy ASR: {res_greedy['asr']:.4%}")
    
    # --- Structural Analysis ---
    print("\n--- [3] Attack Detectability (Unnoticeability) ---")
    metrics = compute_unnoticeability_metric(test_data.edge_index, perturbed_greedy, dataset[0].num_nodes)
    print(f"KL-Divergence: {metrics['kl_divergence']:.6f}")
    print(f"Avg Degree Change: {metrics['avg_degree_change_pct']:.4f}%")

if __name__ == "__main__":
    main()