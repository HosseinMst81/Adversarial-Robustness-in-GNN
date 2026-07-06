# 🛡️ Adversarial Robustness in Graph Neural Networks for Link Prediction

**A Complete Pipeline for Link Prediction under Adversarial Attacks**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](http://makeapullrequest.com)

---

## 📖 Overview

This repository contains a comprehensive implementation of a **complete pipeline for robust link prediction in graph neural networks** under adversarial attacks. The project follows a structured research-oriented approach consisting of three main phases:

1. **Baseline GNN Model** — Train a standard 2-layer GCN for link prediction
2. **Adversarial Attacks** — Implement and analyze **Random** and **Greedy (Gradient-based)** attacks
3. **Defense Mechanisms** — Evaluate **GNN-Guard** and **Adversarial Training** to enhance model robustness

The pipeline is evaluated on two standard citation network datasets: **Cora** and **Citeseer**.

---

## 🎯 Key Results

### Attack Success Rate (ASR) Reduction

| Defense Method | Cora ASR Reduction | Citeseer ASR Reduction |
|:---|:---:|:---:|
| **GNN-Guard** | 49.42% | 69.67% |
| **Adversarial Training** | 54.01% | 34.77% |

### Defense Condition Checks (Project Requirements)

**Requirement:** Clean AUC Drop ≤ 3% AND ASR Improvement ≥ 10%

| Dataset | Model | Clean Drop | ASR Improvement | Status |
|:---|:---|:---:|:---:|:---:|
| **Cora** | GNN-Guard | 1.54% | 49.42% | ✅ **PASS** |
| **Cora** | Adversarial Training | 0.30% | 54.01% | ✅ **PASS** |
| **Citeseer** | GNN-Guard | 1.15% | 69.67% | ✅ **PASS** |
| **Citeseer** | Adversarial Training | -2.75% | 34.77% | ✅ **PASS** |

> **Note:** Negative Clean Drop indicates performance improvement on clean data (Adversarial Training acts as regularizer).

---

## 🏗️ Project Structure

```
Adversarial Robustness in GNN/
├── common/
│   ├── data_utils.py          # Data loading & preprocessing
│   └── metrics.py             # AUC, AP computation
│
├── phase1_baseline/
│   ├── model.py               # LinkPredGNN (2-layer GCN)
│   ├── train.py               # Training & evaluation loops
│   └── main.py                # Baseline training script
│
├── phase2_attack/
│   ├── attack.py              # Random & Greedy attacks
│   └── main_attack.py         # Attack evaluation script
│
├── phase3_defense/
│   ├── defense_models.py      # GNN-Guard implementation
│   ├── adversarial_trainer.py # Adversarial Training logic
│   └── run_defense_comparison.py  # Defense evaluation
│
├── notebooks/
│   └── analysis.ipynb         # Comprehensive analysis & visualization
│
├── models/                    # Saved model checkpoints
│   ├── Cora/
│   │   └── best_model.pt
│   └── Citeseer/
│       └── best_model.pt
│
├── results/                   # Experiment results
│   ├── Cora/
│   │   ├── defense_results.csv
│   │   ├── attack_results.json
│   │   └── training_logs.json
│   └── Citeseer/
│       └── ...
│
├── reports/                   # Generated reports & figures
│   ├── asr_comparison.png
│   ├── defense_tradeoff.png
│   ├── training_curves.png
│   └── *_defense_table.tex
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU (optional, CPU works too)

### Installation

1. **Clone the repository**

```bash
git clone https://github.com/yourusername/Adversarial-Robustness-GNN.git
cd Adversarial-Robustness-GNN
```

2. **Create and activate virtual environment**

```bash
python -m venv pyg_env
source pyg_env/bin/activate  # On Windows: pyg_env\Scripts\activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

### Requirements File (`requirements.txt`)

```
torch>=2.0.0
torch-geometric>=2.3.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.2.0
jupyter>=1.0.0
tqdm>=4.65.0
```

---

## 🚀 Quick Start

### Phase 1: Train Baseline Model

```bash
# Train on Cora
python phase1_baseline/main.py --dataset Cora

# Train on Citeseer
python phase1_baseline/main.py --dataset Citeseer
```

### Phase 2: Attack Evaluation

```bash
# Evaluate attacks on Cora
python phase2_attack/main_attack.py --dataset Cora

# Evaluate attacks on Citeseer
python phase2_attack/main_attack.py --dataset Citeseer
```

### Phase 3: Defense Evaluation

```bash
# Evaluate defenses on Cora
python phase3_defense/run_defense_comparison.py --dataset Cora

# Evaluate defenses on Citeseer
python phase3_defense/run_defense_comparison.py --dataset Citeseer
```

### Full Analysis Notebook

```bash
cd notebooks
jupyter notebook analysis.ipynb
```

---

## 📊 Experimental Results

### Complete Performance Tables

#### Table 1: Results on Cora

| Model | Clean AUC | Attacked AUC | ASR (%) |
|:---|:---:|:---:|:---:|
| Baseline | 0.9699 | 0.9528 | 1.77% |
| GNN-Guard | 0.9550 | 0.9465 | 0.89% |
| Adv-Training | 0.9671 | 0.9592 | 0.81% |

#### Table 2: Results on Citeseer

| Model | Clean AUC | Attacked AUC | ASR (%) |
|:---|:---:|:---:|:---:|
| Baseline | 0.9486 | 0.9336 | 1.58% |
| GNN-Guard | 0.9377 | 0.9332 | 0.48% |
| Adv-Training | 0.9747 | 0.9647 | 1.03% |

---

## 🔍 Key Findings

### 1. Attack Effectiveness

- **Greedy Attack** is ~6-7× more effective than Random Attack
- Attack achieves ASR of **1.77%** on Cora and **1.58%** on Citeseer
- Attack remains **unnoticeable** (KL-Divergence < 0.02)

### 2. Defense Performance

| Dataset | Best Defense | Clean AUC Drop | ASR Reduction | Status |
|:---|:---|:---:|:---:|:---:|
| Cora | Adversarial Training | 0.30% | 54.01% | ✅ PASS |
| Citeseer | GNN-Guard | 1.15% | 69.67% | ✅ PASS |

### 3. Unnoticeability Metrics

| Dataset | KL-Divergence | Avg Degree Change |
|:---|:---:|:---:|
| Cora | 0.0134 | 4.71% |
| Citeseer | 0.0043 | 4.72% |

---

## 🧠 Methodology

### Encoder-Decoder Architecture

```python
class LinkPredGNN(torch.nn.Module):
    def encode(self, x, edge_index):
        # 2-layer GCN for node embeddings
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x
    
    def decode(self, z, edge_label_index):
        # Dot product for link prediction
        src = z[edge_label_index[0]]
        dst = z[edge_label_index[1]]
        return (src * dst).sum(dim=-1)
```

### Attack Strategies

1. **Random Attack**: Adds random edges (baseline)
2. **Greedy Attack**: Iteratively adds edges that maximize loss increase

### Defense Mechanisms

1. **GNN-Guard**: Filters edges based on cosine similarity threshold
2. **Adversarial Training**: Trains on both clean and poisoned graphs

---

## 📈 Visualizations

### Attack Success Rate by Model

![ASR Comparison](reports/asr_comparison.png)

### Defense Trade-off: Clean Drop vs ASR

![Defense Trade-off](reports/defense_tradeoff.png)

### Training Curves

![Training Curves](reports/training_curves.png)

---

## 🔧 Configuration Parameters

| Parameter | Cora | Citeseer | Description |
|:---|:---:|:---:|:---|
| `hidden_channels` | 128 | 128 | Hidden dimension size |
| `out_channels` | 64 | 64 | Embedding dimension |
| `learning_rate` | 0.01 | 0.01 | Adam optimizer LR |
| `weight_decay` | 5e-4 | 5e-4 | L2 regularization |
| `threshold` (GNN-Guard) | 0.10 | 0.12 | Similarity threshold |
| `adv_budget` (Adv-Training) | 20 | 50 | Attack budget during training |
| `adv_weight` (Adv-Training) | 0.5 | 0.7 | Adversarial loss weight |

---

## 🐛 Troubleshooting

### Common Issues & Solutions

| Issue | Solution |
|:---|:---|
| `ModuleNotFoundError: No module named 'common'` | Run from project root or add `sys.path.append(os.path.abspath('..'))` |
| `NaN in model output` | Add epsilon to `compute_similarity` normalization |
| `Out of Memory` | Reduce batch size or use CPU mode |
| `Download failed for Cora/Citeseer` | Use VPN or download manually from GitHub |

---

## 📝 References

### Core Papers

1. Zügner, D., Akbarnejad, A., & Günnemann, S. (2018). **Adversarial Attacks on Neural Networks for Graph Data**. *KDD 2018*.

2. Zhang, M., & Chen, Y. (2018). **Link Prediction Based on Graph Neural Networks**. *NeurIPS 2018*.

3. Zhang, X., & Zitnik, M. (2020). **GNNGUARD: Defending Graph Neural Networks against Adversarial Attacks**. *NeurIPS 2020*.

4. Kipf, T. N., & Welling, M. (2017). **Semi-Supervised Classification with Graph Convolutional Networks**. *ICLR 2017*.

### Libraries

- **PyTorch Geometric**: [https://pyg.org/](https://pyg.org/)
- **DeepRobust**: [https://github.com/DSE-MSU/DeepRobust](https://github.com/DSE-MSU/DeepRobust)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍🎓 Author

**Your Name**  
Master's Student in Dynamic Complex Networks  
University of Isfahan

---

## 🙏 Acknowledgments

- Dr. Afsaneh Fatemi for project supervision and guidance
- Course teaching assistants for valuable feedback
- PyTorch Geometric and DeepRobust communities

---

## ⭐ Citation

If you find this work useful, please consider citing:

```bibtex
@misc{adversarial_gnn_link_prediction,
  author = {HoMst},
  title = {Adversarial Robustness in Graph Neural Networks for Link Prediction},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/HosseinMst81/Adversarial-Robustness-GNN}}
}
```

---

## 📬 Contact

For questions, issues, or collaborations, please open an issue on GitHub or contact:

- **Email**: hoss3inmostaj3ran0916@gmail.com | h.mostajeran@eng.ui.ac.ir
- **GitHub**: [@HosseinMst81](https://github.com/HosseinMst81)

---

> **Built with ❤️ for the Dynamic Complex Networks Course**