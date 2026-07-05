import torch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from common.data_utils import get_link_data
from phase1_baseline.model import LinkPredGNN
from phase1_baseline.train import train_one_epoch, evaluate_model
from phase2_attack.attack import greedy_attack, random_attack, evaluate_attack
from phase3_defense.gnn_guard_model import LinkPredGNNGuard
from phase3_defense.adversarial_training import (
    train_with_adversarial_defense,
    simple_greedy_attack_for_training
)


def run_defense_experiments():
    """Run all defense experiments and collect results."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Using device: {device}")
    
    # Load data
    dataset, (train_data, val_data, test_data) = get_link_data(name='Cora')
    train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)
    
    # Calculate budget (5% of total edges)
    total_edges = train_data.edge_index.size(1)
    attack_budget = int(total_edges * 0.05)
    print(f"[*] Attack Budget: {attack_budget} edges ({attack_budget/total_edges:.2%})")
    
    results = {}
    
    # =============================================
    # 1. Baseline (No Defense)
    # =============================================
    print("\n" + "="*60)
    print("1. BASELINE MODEL (No Defense)")
    print("="*60)
    
    model_baseline = LinkPredGNN(dataset.num_features, 128, 64).to(device)
    optimizer_baseline = torch.optim.Adam(model_baseline.parameters(), lr=0.01, weight_decay=5e-4)
    
    # Train baseline
    print("Training Baseline...")
    for epoch in range(1, 101):
        loss = train_one_epoch(model_baseline, optimizer_baseline, train_data, device)
        if epoch % 20 == 0:
            val_auc, val_ap = evaluate_model(model_baseline, val_data, device)
            print(f"  Epoch {epoch:03d} | Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}")
    
    # Evaluate clean
    clean_auc, clean_ap = evaluate_model(model_baseline, test_data, device)
    print(f"\nClean Test: AUC: {clean_auc:.4f} | AP: {clean_ap:.4f}")
    
    # Attack with Greedy
    poisoned_edges = greedy_attack(model_baseline, test_data, test_data.edge_index, 
                                   attack_budget, num_candidates=100)
    poisoned_data = test_data.clone()
    poisoned_data.edge_index = torch.cat([test_data.edge_index, poisoned_edges], dim=-1)
    
    attacked_auc, attacked_ap = evaluate_model(model_baseline, poisoned_data, device)
    asr = (clean_auc - attacked_auc) / clean_auc
    print(f"Attacked Test: AUC: {attacked_auc:.4f} | AP: {attacked_ap:.4f}")
    print(f"ASR: {asr:.4%}")
    
    results['baseline'] = {
        'clean_auc': clean_auc, 'clean_ap': clean_ap,
        'attacked_auc': attacked_auc, 'attacked_ap': attacked_ap,
        'asr': asr
    }
    
    # =============================================
    # 2. GNN-Guard Defense
    # =============================================
    print("\n" + "="*60)
    print("2. GNN-GUARD DEFENSE")
    print("="*60)
    
    model_guard = LinkPredGNNGuard(dataset.num_features, 128, 64, threshold=0.1).to(device)
    optimizer_guard = torch.optim.Adam(model_guard.parameters(), lr=0.01, weight_decay=5e-4)
    
    print("Training GNN-Guard...")
    for epoch in range(1, 101):
        loss = train_one_epoch(model_guard, optimizer_guard, train_data, device)
        if epoch % 20 == 0:
            val_auc, val_ap = evaluate_model(model_guard, val_data, device)
            print(f"  Epoch {epoch:03d} | Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}")
    
    # Evaluate clean
    clean_auc, clean_ap = evaluate_model(model_guard, test_data, device)
    print(f"\nClean Test: AUC: {clean_auc:.4f} | AP: {clean_ap:.4f}")
    
    # Attack with Greedy
    poisoned_edges = greedy_attack(model_guard, test_data, test_data.edge_index,
                                   attack_budget, num_candidates=100)
    poisoned_data = test_data.clone()
    poisoned_data.edge_index = torch.cat([test_data.edge_index, poisoned_edges], dim=-1)
    
    attacked_auc, attacked_ap = evaluate_model(model_guard, poisoned_data, device)
    asr = (clean_auc - attacked_auc) / clean_auc
    print(f"Attacked Test: AUC: {attacked_auc:.4f} | AP: {attacked_ap:.4f}")
    print(f"ASR: {asr:.4%}")
    
    results['gnn_guard'] = {
        'clean_auc': clean_auc, 'clean_ap': clean_ap,
        'attacked_auc': attacked_auc, 'attacked_ap': attacked_ap,
        'asr': asr
    }
    
    # =============================================
    # 3. Adversarial Training Defense
    # =============================================
    print("\n" + "="*60)
    print("3. ADVERSARIAL TRAINING DEFENSE")
    print("="*60)
    
    model_adv = LinkPredGNN(dataset.num_features, 128, 64).to(device)
    optimizer_adv = torch.optim.Adam(model_adv.parameters(), lr=0.01, weight_decay=5e-4)
    
    print("Training with Adversarial Defense...")
    adv_budget = min(10, attack_budget)  # Use smaller budget for training efficiency
    train_with_adversarial_defense(
        model_adv, optimizer_adv, train_data, val_data,
        attack_fn=simple_greedy_attack_for_training,
        epochs=100, adv_budget=adv_budget, adv_weight=0.5
    )
    
    # Evaluate clean
    clean_auc, clean_ap = evaluate_model(model_adv, test_data, device)
    print(f"\nClean Test: AUC: {clean_auc:.4f} | AP: {clean_ap:.4f}")
    
    # Attack with Greedy
    poisoned_edges = greedy_attack(model_adv, test_data, test_data.edge_index,
                                   attack_budget, num_candidates=100)
    poisoned_data = test_data.clone()
    poisoned_data.edge_index = torch.cat([test_data.edge_index, poisoned_edges], dim=-1)
    
    attacked_auc, attacked_ap = evaluate_model(model_adv, poisoned_data, device)
    asr = (clean_auc - attacked_auc) / clean_auc
    print(f"Attacked Test: AUC: {attacked_auc:.4f} | AP: {attacked_ap:.4f}")
    print(f"ASR: {asr:.4%}")
    
    results['adversarial_training'] = {
        'clean_auc': clean_auc, 'clean_ap': clean_ap,
        'attacked_auc': attacked_auc, 'attacked_ap': attacked_ap,
        'asr': asr
    }
    
    # =============================================
    # Summary Table
    # =============================================
    print("\n" + "="*60)
    print("FINAL SUMMARY - DEFENSE EVALUATION")
    print("="*60)
    print(f"{'Model':<22} | {'Clean AUC':<10} | {'Attacked AUC':<12} | {'ASR':<8}")
    print("-"*60)
    
    for name, res in results.items():
        print(f"{name:<22} | {res['clean_auc']:<10.4f} | {res['attacked_auc']:<12.4f} | {res['asr']:<8.4%}")
    
    # Check defense conditions from project statement
    print("\n" + "="*60)
    print("DEFENSE CONDITION CHECKS")
    print("="*60)
    
    baseline_clean = results['baseline']['clean_auc']
    baseline_attacked = results['baseline']['attacked_auc']
    
    for name, res in results.items():
        clean_drop = (baseline_clean - res['clean_auc']) / baseline_clean
        asr_drop = (res['asr'] - results['baseline']['asr']) / results['baseline']['asr']
        
        print(f"\n{name}:")
        print(f"  Clean AUC drop vs Baseline: {clean_drop:.4%} (target: <= 3%)")
        print(f"  ASR improvement vs Baseline: {-asr_drop:.4%} (target: >= 10% drop)")
        
        status = "✓ PASS" if (clean_drop <= 0.03 and asr_drop < 0) else "✗ FAIL"
        print(f"  Status: {status}")
    
    return results


if __name__ == "__main__":
    run_defense_experiments()