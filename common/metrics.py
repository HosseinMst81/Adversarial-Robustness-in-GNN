from sklearn.metrics import roc_auc_score, average_precision_score

def compute_metrics(logits, labels):
    """
    Computes AUC and AP from logits and ground truth labels.
    """
    probs = logits.sigmoid().detach().cpu().numpy()
    labels = labels.cpu().numpy()
    
    auc = roc_auc_score(labels, probs)
    ap = average_precision_score(labels, probs)
    return auc, ap