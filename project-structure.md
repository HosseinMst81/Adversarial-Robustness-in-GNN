# Project Structure

Generated on: 7/5/2026, 5:49:45 PM
Root: d:\Daneshgoh\Master\Term 2\Dynamic Complex Networks\Final Project\Adversarial Robustness in GNN
Excluded: .git, common/__pycache__, data, phase1_baseline/__pycache__, phase2_attack/__pycache__, phase3_defense/__pycache__, pyg_env

```
├── common/
│   ├── data_utils.py
│   └── metrics.py
├── models/
│   └── best_model.pt
├── phase1_baseline/
│   ├── data/
│   │   └── Cora/
│   │       ├── processed/
│   │       │   ├── data.pt
│   │       │   ├── pre_filter.pt
│   │       │   └── pre_transform.pt
│   │       └── raw/
│   │           ├── ind.cora.allx
│   │           ├── ind.cora.ally
│   │           ├── ind.cora.graph
│   │           ├── ind.cora.test.index
│   │           ├── ind.cora.tx
│   │           ├── ind.cora.ty
│   │           ├── ind.cora.x
│   │           └── ind.cora.y
│   ├── main.py
│   ├── model.py
│   └── train.py
├── phase2_attack/
│   ├── data/
│   │   └── Cora/
│   │       ├── processed/
│   │       │   ├── data.pt
│   │       │   ├── pre_filter.pt
│   │       │   └── pre_transform.pt
│   │       └── raw/
│   │           ├── ind.cora.allx
│   │           ├── ind.cora.ally
│   │           ├── ind.cora.graph
│   │           ├── ind.cora.test.index
│   │           ├── ind.cora.tx
│   │           ├── ind.cora.ty
│   │           ├── ind.cora.x
│   │           └── ind.cora.y
│   ├── attack.py
│   └── main_attack.py
├── phase3_defense/
│   ├── data/
│   │   └── Cora/
│   │       ├── processed/
│   │       │   ├── data.pt
│   │       │   ├── pre_filter.pt
│   │       │   └── pre_transform.pt
│   │       └── raw/
│   │           ├── ind.cora.allx
│   │           ├── ind.cora.ally
│   │           ├── ind.cora.graph
│   │           ├── ind.cora.test.index
│   │           ├── ind.cora.tx
│   │           ├── ind.cora.ty
│   │           ├── ind.cora.x
│   │           └── ind.cora.y
│   ├── adversarial_trainer.py
│   ├── defense_models.py
│   └── run_defense_comparison.py
├── phase4_analysis/
├── .gitignore
├── README.md
└── requirements.txt
```