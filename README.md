
txt```
project/
│
├── data/                   # Auto-downloaded datasets (Cora, Citeseer)
├── weights/                # To save trained model checkpoints (.pt files)
│
├── common/                 # Shared logic used across all phases
│   ├── __init__.py
│   ├── data_utils.py       # Data loading and RandomLinkSplit logic
│   └── metrics.py          # Shared evaluation functions (AUC, AP)
│
├── phase1_baseline/
│   ├── model.py            # Simple GNN architecture
│   ├── train.py            # Training script for baseline
│   └── run_baseline.py     # Main script to execute Phase 1
│
├── phase2_attack/
│   ├── attacker.py         # Nettack and RandomAttack implementation
│   └── run_attack.py       # Script to attack the baseline model
│
├── phase3_defense/
│   ├── robust_model.py     # GNN-Guard and Adversarial Training implementation
│   └── run_defense.py      # Script to train and test robust models
│
├── phase4_analysis/
│   ├── analysis.ipynb      # Final plots, comparisons, and table generation
│   └── visualization.py    # Functions for plotting graphs and distributions
│
├── .gitignore              # To exclude __pycache__, data/, and weights/ from Git
├── README.md               # Professional documentation for your GitHub
├── requirements.txt        # List of dependencies (torch, torch_geometric, etc.)
└── report.pdf              # Your final academic report
```

rtl```
پوشه common/: در تمام فازها شما نیاز دارید که دیتاست را بارگذاری کنید یا AUC را محاسبه کنید. اگر این کدها را در یک جای مشترک بنویسید، اگر تغییری در نحوه محاسبه بخواهید بدهید، فقط یک فایل را ویرایش می‌کنید.
پوشه weights/: آموزش مدل‌ها (مخصوصاً در فاز دفاع) ممکن است زمان‌بر باشد. بهتر است مدل‌های آموزش‌دیده را ذخیره کنید تا در فاز analysis مجبور نباشید دوباره همه چیز را از اول آموزش دهید.
```