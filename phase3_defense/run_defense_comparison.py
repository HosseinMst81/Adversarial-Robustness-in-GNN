
import torch
import os
import sys
import json
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from common.data_utils import get_link_data
from phase1_baseline.model import LinkPredGNN
from phase1_baseline.train import evaluate_model
from phase3_defense.defense_models import GNNGuardModel
from phase3_defense.adversarial_trainer import adversarial_training_step
from phase2_attack.attack import random_attack, greedy_attack, evaluate_attack

TEST_MODE = False # Just for test : very quick

def main(dataset_name='Cora', test_mode=TEST_MODE):
    """
    Run defense evaluation on specified dataset and save results.
    """
   
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Using device: {device}")
    print(f"[*] Dataset: {dataset_name}")
    
    # Load data
    dataset, (train_data, val_data, test_data) = get_link_data(name=dataset_name)
    train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)
    
    budget = int(train_data.edge_index.size(1) * 0.05)
    print(f"[*] Attack Budget: {budget} edges ({budget/train_data.edge_index.size(1):.2%})")
     
    if test_mode:
        epochs = 10                     
        attack_budget = min(10, budget) 
        num_candidates = 5             
    else:
        epochs = 100
        attack_budget = budget
        num_candidates = 50
        
    # Results storage
    results = []
    
    # --- Setup Models ---
    models_config = {
        "Baseline": LinkPredGNN(dataset.num_features, 128, 64).to(device),
        "GNN-Guard": GNNGuardModel(dataset.num_features, 128, 64, threshold=0.08).to(device),
        "Adv-Training": LinkPredGNN(dataset.num_features, 128, 64).to(device)
    }
    
    # Dictionary to store training logs
    training_logs = {}
    
    for name, model in models_config.items():
        print(f"\n{'='*50}")
        print(f"[*] Training {name}...")
        print('='*50)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        model_logs = {'epochs': [], 'losses': [], 'val_auc': [], 'val_ap': []}
        
        for epoch in range(1, epochs+1):
            if name == "Adv-Training":
                # Adversarial training with random attack
                loss = adversarial_training_step(
                    model, optimizer, train_data, 
                    attack_fn=random_attack, 
                    adv_budget=min(50, budget),  # Changed from 20 to 50 to improve
                    adv_weight=0.7
                )
            else:
                # Standard training
                model.train()
                optimizer.zero_grad()
                out = model(
                    train_data.x, 
                    train_data.edge_index, 
                    train_data.edge_label_index
                )
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    out, 
                    train_data.edge_label
                )
                loss.backward()
                optimizer.step()
            
            # Log every 10 epochs
            if epoch % 10 == 0:
                val_auc, val_ap = evaluate_model(model, val_data, device)
                model_logs['epochs'].append(epoch)
                model_logs['losses'].append(loss)
                model_logs['val_auc'].append(val_auc)
                model_logs['val_ap'].append(val_ap)
                print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}")
        
        training_logs[name] = model_logs
        
        # --- Evaluation ---
        # 1. Clean Accuracy
        clean_auc, clean_ap = evaluate_model(model, test_data, device)
        print(f"\nClean Test: AUC: {clean_auc:.4f} | AP: {clean_ap:.4f}")
        
        # 2. Performance under Greedy Attack
        print(f"[*] Attacking {name} with Greedy Attacker...")
        # Use subset of labels for speed
        perturbed_edges = greedy_attack(
            model, 
            test_data, 
            test_data.edge_label_index[:, :500],  # Subset for speed
            attack_budget, 
            num_candidates=num_candidates
        )
        
        # Evaluate attack impact
        attack_result = evaluate_attack(
            model, 
            test_data, 
            perturbed_edges, 
            test_data.edge_label_index
        )
        
        result_entry = {
            "Model": name,
            "Clean AUC": clean_auc,
            "Clean AP": clean_ap,
            "Attacked AUC": attack_result['auc_attacked'],
            "Attacked AP": attack_result['ap_attacked'],
            "ASR (%)": attack_result['asr'] * 100
        }
        results.append(result_entry)
        
        print(f"Attacked Test: AUC: {attack_result['auc_attacked']:.4f} | AP: {attack_result['ap_attacked']:.4f}")
        print(f"ASR: {attack_result['asr']:.4%}")
    
    # --- Create DataFrame and Calculate Clean Drop ---
    df = pd.DataFrame(results)
    
    # Calculate Clean Drop relative to Baseline
    baseline_clean_auc = df[df['Model'] == 'Baseline']['Clean AUC'].values[0]
    df['Clean Drop (%)'] = ((baseline_clean_auc - df['Clean AUC']) / baseline_clean_auc) * 100
    
    # Calculate ASR Improvement
    baseline_asr = df[df['Model'] == 'Baseline']['ASR (%)'].values[0]
    df['ASR Improvement (%)'] = ((baseline_asr - df['ASR (%)']) / baseline_asr) * 100
    
    # --- Print Summary ---
    print("\n" + "="*60)
    print("FINAL DEFENSE EVALUATION SUMMARY")
    print("="*60)
    print(df.to_string(index=False))
    
    # --- Condition Checks (from Project Page 12) ---
    print("\n" + "="*60)
    print("DEFENSE CONDITION CHECKS")
    print("="*60)
    
    for idx, row in df.iterrows():
        if row['Model'] == 'Baseline':
            continue
            
        clean_drop = row['Clean Drop (%)']
        asr_improvement = (baseline_asr - row['ASR (%)']) / baseline_asr * 100
        
        # Condition 1: Clean AUC drop <= 3%
        cond1_pass = clean_drop <= 3.0
        # Condition 2: ASR improvement >= 10%
        cond2_pass = asr_improvement >= 10.0
        
        status = "PASS ✅" if (cond1_pass and cond2_pass) else "FAIL ❌"
        
        print(f"\n{row['Model']}:")
        print(f"  Clean AUC drop vs Baseline: {clean_drop:.2f}% (target: <= 3%) -> {'✅' if cond1_pass else '❌'}")
        print(f"  ASR improvement vs Baseline: {asr_improvement:.2f}% (target: >= 10%) -> {'✅' if cond2_pass else '❌'}")
        print(f"  Status: {status}")
    
    # --- Save Results ---
    results_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 
        '..', 
        'results', 
        dataset_name
    )
    os.makedirs(results_dir, exist_ok=True)
    
    # Save CSV
    csv_path = os.path.join(results_dir, 'defense_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\n[+] Results saved to: {csv_path}")
    
    def convert_tensors_to_float(obj):
        if isinstance(obj, dict):
            return {k: convert_tensors_to_float(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_tensors_to_float(v) for v in obj]
        elif isinstance(obj, torch.Tensor):
            return obj.item() if obj.numel() == 1 else obj.tolist()
        else:
            return obj
    
    # Save training logs
    logs_serializable = convert_tensors_to_float(training_logs)
    
    logs_path = os.path.join(results_dir, 'training_logs.json')
    
    with open(logs_path, 'w') as f:
        json.dump(logs_serializable, f, indent=2)
        
    print(f"[+] Training logs saved to: {logs_path}")
    
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Cora', choices=['Cora', 'Citeseer'])
    args = parser.parse_args()
    main(dataset_name=args.dataset)