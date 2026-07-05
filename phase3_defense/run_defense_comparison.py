import torch
import os
import sys
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from common.data_utils import get_link_data
from phase1_baseline.model import LinkPredGNN
from phase1_baseline.train import evaluate_model
from phase3_defense.defense_models import GNNGuardModel
from phase3_defense.adversarial_trainer import adversarial_training_step
from phase2_attack.attack import random_attack, greedy_attack, evaluate_attack

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset, (train_data, val_data, test_data) = get_link_data(name='Cora')
    train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)
    
    budget = int(train_data.edge_index.size(1) * 0.05)
    results = []

    # --- Setup Models ---
    models = {
        "Baseline": LinkPredGNN(dataset.num_features, 128, 64).to(device),
        "GNN-Guard": GNNGuardModel(dataset.num_features, 128, 64, threshold=0.1).to(device),
        "Adv-Training": LinkPredGNN(dataset.num_features, 128, 64).to(device)
    }

    for name, model in models.items():
        print(f"\n[*] Training {name}...")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        
        for epoch in range(1, 101):
            if name == "Adv-Training":
                # Using random_attack as attack_fn for training efficiency
                loss = adversarial_training_step(model, optimizer, train_data, random_attack, budget)
            else:
                # Standard training for Baseline and GNN-Guard
                model.train()
                optimizer.zero_grad()
                out = model(train_data.x, train_data.edge_index, train_data.edge_label_index)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out, train_data.edge_label)
                loss.backward()
                optimizer.step()

        # --- Evaluation ---
        # 1. Clean Accuracy
        clean_auc, clean_ap = evaluate_model(model, test_data, device)
        
        # 2. Performance under Greedy Attack (Phase 2 attack)
        print(f"[*] Attacking {name} with Greedy Attacker...")
        # (Using a smaller subset of labels for greedy attack speed in this demo)
        perturbed_edges = greedy_attack(model, test_data, test_data.edge_label_index[:, :200], budget, num_candidates=50)
        attack_results = evaluate_attack(model, test_data, perturbed_edges, test_data.edge_label_index)
        
        results.append({
            "Model": name,
            "Clean AUC": clean_auc,
            "Attacked AUC": attack_results['auc_attacked'],
            "ASR (%)": attack_results['asr'] * 100,
            "Clean Drop (%)": ((results[0]["Clean AUC"] - clean_auc)/results[0]["Clean AUC"]*100) if len(results)>0 else 0
        })

    # --- Final Summary Table ---
    df = pd.DataFrame(results)
    print("\n" + "="*50)
    print("FINAL DEFENSE EVALUATION SUMMARY")
    print("="*50)
    print(df.to_string(index=False))
    
    # Check constraints from Doc page 12
    baseline_auc = results[0]["Clean AUC"]
    for res in results[1:]:
        drop = res["Clean Drop (%)"]
        status = "PASS ✅" if drop <= 3.0 else "FAIL ❌"
        print(f"\nCondition Check [{res['Model']}]: Clean AUC drop vs Baseline: {drop:.2f}% | Status: {status}")

if __name__ == "__main__":
    main()