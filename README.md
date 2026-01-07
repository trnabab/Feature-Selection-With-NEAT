# Feature Selection with NEAT (NeuroEvolution)

Learning project that uses a simple NEAT-inspired evolutionary algorithm to pick a compact subset of features that keeps model performance high while penalizing unnecessary features.

## What this is
- **Goal:** Learn a binary feature mask for a classifier, balancing validation performance and number of selected features.
- **Approach:** Lightweight genetic algorithm inspired by NEAT concepts (genome = binary mask, crossover, mutation, optional speciation). Baselines include all features, SelectKBest, and L1-logistic regression.
- **Status:** Scaffolding in place; implementation steps will be added incrementally.

## Install (Python 3.11+)
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e .
```

## Quick start
Implementation steps will be added incrementally with guidance. A simple CLI entry point will be created later.

## Baselines (current)
- Logistic regression on all encoded features (`feature_selection_neat.baseline.log_reg_auc`).
- SelectKBest + logistic regression with tunable k (`feature_selection_neat.baseline.select_kbest_log_reg`).

## Evolution plan (next)
- Genome: binary mask over features (1 = select, 0 = drop).
- Fitness: validation AUC minus penalty * (selected_features / total_features) to discourage large masks.
- Variation: uniform crossover; mutation flips bits with some probability.
- Selection: rank by fitness; keep best; optional early stopping if fitness plateaus.
- No leakage: fitness uses only train/val; test is used once at the end.

## Tests
After `pip install -e .`, run `python -m pytest -q`.

## Roadmap (teaching checkpoints)
1) Explain feature selection and why evolutionary search helps.
2) Define genome + fitness (no data leakage).
3) Add baselines (all features, SelectKBest, L1-logreg).
4) Implement evolution loop with logging.
5) Save artifacts (mask JSON, metrics, plots).
6) Add tests and CLI polish.
7) Optional: speciation / early stopping.

## Repo layout
- `src/feature_selection_neat/` – core code and CLI entry point.
- `tests/` – unit tests.
- `scripts/` – helper scripts (later).
- `notebooks/` – exploratory notebooks (optional).
- `outputs/` – run artifacts.

## License
MIT (see `LICENSE`).
