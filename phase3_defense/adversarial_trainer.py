import torch
import torch.nn.functional as F

def adversarial_training_step(model, optimizer, train_data, attack_fn, adv_budget, adv_weight=0.5):

    model.train()
    optimizer.zero_grad()

    # 1. Loss on clean data
    z_clean = model.encode(train_data.x, train_data.edge_index)
    out_clean = model.decode(z_clean, train_data.edge_label_index)
    loss_clean = F.binary_cross_entropy_with_logits(out_clean, train_data.edge_label)

    # 2. Generate poisoned version (Simulating the attacker)
    # Using torch.no_grad() for attack generation as per doc
    with torch.no_grad():
        perturbed_edge_index = attack_fn(train_data.edge_index, train_data.x.size(0), adv_budget)
        perturbed_edge_index = perturbed_edge_index.to(train_data.x.device)

    # 3. Loss on poisoned data
    z_adv = model.encode(train_data.x, perturbed_edge_index)
    out_adv = model.decode(z_adv, train_data.edge_label_index)
    loss_adv = F.binary_cross_entropy_with_logits(out_adv, train_data.edge_label)

    # 4. Combined loss (1 - alpha)*Clean + alpha*Adv
    loss = (1 - adv_weight) * loss_clean + adv_weight * loss_adv
    loss.backward()
    optimizer.step()

    return loss.item()