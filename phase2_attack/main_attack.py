import torch
import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from common.data_utils import get_link_data
from phase1_baseline.model import LinkPredGNN
from phase2_attack.attack import random_attack, greedy_attack, evaluate_attack, compute_unnoticeability_metric


def main(dataset_name='Cora'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Using device: {device}")
    print(f"[*] Dataset: {dataset_name}")
    
    # 1. Load Data
    dataset, (train_data, val_data, test_data) = get_link_data(name=dataset_name)
    train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)
    
    # 2. Load Model
    model = LinkPredGNN(dataset.num_features, 128, 64).to(device)
    model_path = os.path.join(
        os.path.dirname(__file__), 
        '..', 
        'models', 
        dataset_name, 
        'best_model.pt'
    )
    
    if not os.path.exists(model_path):
        print(f"[!] Model not found: {model_path}. Run Phase 1 first.")
        return
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("[+] Model loaded successfully.")
    
    # 3. Setup Budget (5%)
    budget = int(train_data.edge_index.size(1) * 0.05)
    print(f"[*] Attack Budget: {budget} edges")
    
    results = {
        'dataset': dataset_name,
        'budget': budget,
        'random_attack': {},
        'greedy_attack': {}
    }
    
    # --- Random Attack ---
    print("\n--- [1] Random Attack ---")
    rand_added = random_attack(train_data.edge_index, dataset[0].num_nodes, budget).to(device)
    perturbed_rand = torch.cat([test_data.edge_index, rand_added], dim=-1)
    res_rand = evaluate_attack(model, test_data, perturbed_rand, test_data.edge_label_index)
    results['random_attack'] = {
        'auc_clean': res_rand['auc_clean'],
        'ap_clean': res_rand['ap_clean'],
        'auc_attacked': res_rand['auc_attacked'],
        'ap_attacked': res_rand['ap_attacked'],
        'asr': res_rand['asr']
    }
    print(f"Random Attack Results:")
    print(f"  Clean AUC: {res_rand['auc_clean']:.4f}")
    print(f"  Attacked AUC: {res_rand['auc_attacked']:.4f}")
    print(f"  ASR: {res_rand['asr']:.4%}")
    
    # --- Greedy Attack ---
    print("\n--- [2] Greedy Attack ---")
    # For performance, we attack based on a subset of labels
    perturbed_greedy = greedy_attack(
        model, 
        test_data, 
        test_data.edge_label_index[:, :500], 
        budget, 
        num_candidates=100
    )
    res_greedy = evaluate_attack(model, test_data, perturbed_greedy, test_data.edge_label_index)
    results['greedy_attack'] = {
        'auc_clean': res_greedy['auc_clean'],
        'ap_clean': res_greedy['ap_clean'],
        'auc_attacked': res_greedy['auc_attacked'],
        'ap_attacked': res_greedy['ap_attacked'],
        'asr': res_greedy['asr']
    }
    print(f"Greedy Attack Results:")
    print(f"  Clean AUC: {res_greedy['auc_clean']:.4f}")
    print(f"  Attacked AUC: {res_greedy['auc_attacked']:.4f}")
    print(f"  ASR: {res_greedy['asr']:.4%}")
    
    # --- Unnoticeability ---
    print("\n--- [3] Attack Detectability ---")
    metrics = compute_unnoticeability_metric(
        test_data.edge_index, 
        perturbed_greedy, 
        dataset[0].num_nodes # type: ignore
    )
    results['unnoticeability'] = {
        'kl_divergence': metrics['kl_divergence'],
        'avg_degree_change_pct': metrics['avg_degree_change_pct']
    }
    print(f"KL-Divergence: {metrics['kl_divergence']:.6f}")
    print(f"Avg Degree Change: {metrics['avg_degree_change_pct']:.4f}%")
    
    # --- Save Results ---
    results_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 
        '..', 
        'results', 
        dataset_name
    )
    os.makedirs(results_dir, exist_ok=True)
    
    results_path = os.path.join(results_dir, 'attack_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[+] Results saved to: {results_path}")
    
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Cora', choices=['Cora', 'Citeseer'])
    args = parser.parse_args()
    main(dataset_name=args.dataset)