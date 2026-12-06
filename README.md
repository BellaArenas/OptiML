# OptiML

A self-optimizing machine-learning web application built with Python and [Dash](https://dash.plotly.com/). Upload a tabular dataset, and OptiML handles preprocessing, model selection, hyperparameter tuning, and interpretation — with interactive visuals at every step.

## Features

- **Flexible data ingestion** — CSV upload with automatic encoding detection and column-type classification (numeric, categorical, SMILES)
- **Preprocessing** — unit conversion, log transformations, one-hot encoding, and RDKit-based SMILES featurization for chemical datasets
- **Automated model search** — fits and compares regression models (linear, regularized, tree ensembles, SVR, PLS) with repeated k-fold cross-validation and randomized hyperparameter search
- **Interpretability** — SHAP beeswarm, bar, heatmap, and waterfall plots plus partial-dependence analysis to explain what drives predictions
- **Feature optimization** — SciPy-based inverse design: back-calculates the feature values needed to reach a desired target outcome

## Getting started

Requires Python 3.9+.

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:8050 in your browser.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Dash app entry point |
| `layout.py` | UI layout and styling |
| `callbacks.py` | Interactive callbacks: upload, training, plotting |
| `algorithms.py` | Model registry and hyperparameter search spaces |
| `utils.py` | Preprocessing, featurization, and plotting helpers |
| `config.py` | Cross-validation configuration |

## Roadmap

- Classification and neural-network model support (dropdowns are placeholders today)
- Guard against divide-by-zero in log transforms
- Tests and CI

## License

[MIT](LICENSE)
