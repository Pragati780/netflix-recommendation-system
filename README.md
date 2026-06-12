# Project Architecture

## Overview

This project follows a **modular, layered architecture** with clear separation between:
- Data ingestion and preprocessing
- Model logic
- Evaluation
- Visualization
- Orchestration (scripts)

## Directory Structure

```
netflix-recsys/
├── configs/
│   └── config.yaml          # Single source of truth for all parameters
├── data/
│   ├── raw/                 # Original unprocessed files (gitignored)
│   ├── processed/           # ratings.csv, movies.csv (input to project)
│   └── interim/             # Intermediate artifacts (sampled subsets)
├── models/                  # Serialized trained models (.pkl)
├── notebooks/               # Jupyter notebooks (EDA, experiments)
├── reports/
│   ├── figures/             # All saved plots
│   └── *.csv / *.json       # Evaluation results
├── scripts/
│   ├── run_eda.py           # Standalone EDA runner
│   ├── train_models.py      # Full training + evaluation pipeline
│   └── generate_recommendations.py
├── src/
│   ├── data/
│   │   ├── loader.py        # Load & validate data
│   │   └── splitter.py      # Train/test split strategies
│   ├── models/
│   │   ├── item_cf.py       # Item-Based Collaborative Filtering
│   │   └── svd_model.py     # SVD Matrix Factorization
│   ├── evaluation/
│   │   ├── metrics.py       # All metric implementations
│   │   └── evaluator.py     # Evaluation orchestration
│   ├── visualization/
│   │   └── eda_plots.py     # All matplotlib/seaborn figures
│   └── utils/
│       ├── config_loader.py
│       ├── logger.py
│       └── helpers.py
└── tests/                   # Pytest unit tests
```

## Design Decisions

### 1. Centralized Configuration
All hyperparameters, paths, and thresholds live in `configs/config.yaml`.
No magic numbers in code. Easy to tune without touching source files.

### 2. Clean Module Boundaries
- `src/data` — knows nothing about models
- `src/models` — knows nothing about evaluation
- `src/evaluation` — depends only on predictions, not model internals
- `scripts/` — orchestration only; delegates to `src/`

### 3. Reproducibility
- `random_seed` in config propagates everywhere
- All outputs saved deterministically
- `requirements.txt` pins package versions

### 4. Testability
Each module is independently testable. Synthetic fixtures isolate unit tests
from real data dependencies.