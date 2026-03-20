# ModiFace Perception Pipeline

Utilities, experiments, and report artifacts for a perception-aware makeup analysis pipeline built on top of ModiFace Virtual Try-On images.

## What is in this repo

This repository has two main parts:

- `src/preprocessing/`: reusable Python utilities for cleaning raw annotations, measuring annotator agreement, computing reliability weights, and aggregating soft labels.
- `scripts/`: command-line entry points for preprocessing raw annotation exports and generating exploratory visualizations.

Additional assets are kept alongside the code:

- `Perception model/`: notebook, documentation, and evaluation artifacts for the perception model experiment.
- `tests/`: regression tests for the preprocessing utilities.

## Project structure

```text
.
├── README.md
├── pyproject.toml
├── requirements.txt
├── scripts/
│   ├── __init__.py
│   ├── preprocess_annotations.py
│   └── visualize_data.py
├── src/
│   ├── __init__.py
│   └── preprocessing/
│       ├── __init__.py
│       ├── agreement_metrics.py
│       ├── annotator_reliability.py
│       ├── augmentation.py
│       ├── data_loader.py
│       ├── label_aggregator.py
│       └── report_generator.py
├── tests/
│   └── test_preprocessing.py
└── Perception model/
    ├── Copy of Perception Model.ipynb
    ├── Perception Model Documentation.pdf
    ├── curves_training.png
    ├── cm_age_VAL_TEST_rownorm.png
    ├── cm_energy3_VAL_TEST_rownorm.png
    └── metrics_summary.csv
```

## Quick start

Create a fresh environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run preprocessing on a raw annotation export:

```bash
python scripts/preprocess_annotations.py \
  --input_csv Annotations.csv \
  --output_dir data/processed
```

Generate visual summaries from the processed outputs:

```bash
python scripts/visualize_data.py \
  --raw_csv Annotations.csv \
  --input_dir data/processed \
  --output_dir data/visualizations
```

Run tests:

```bash
python -m pytest -q
```

## What the preprocessing pipeline does

The preprocessing step turns multi-rater annotation exports into model-ready targets.

- Validates the raw schema and standardizes category values.
- Computes agreement statistics such as Fleiss' Kappa and per-image disagreement scores.
- Scores annotator reliability with leave-one-out consensus.
- Aggregates labels into soft probability targets with Dirichlet smoothing.
- Produces sample weights that can be used during training.

The main output is `annotations_aggregated.csv`, which stores one row per image with:

- hard labels for each task
- soft probability targets for categorical and ordinal tasks
- personality probabilities
- metadata such as number of raters and sample weights

## Notes on tracked assets

Large model weights and generated data outputs are intentionally ignored in `.gitignore` so the repository stays lightweight and easy to clone. The notebook and lightweight summary artifacts in `Perception model/` remain available for inspection.

## Status

This codebase is a research prototype prepared for public review. It is organized, tested, and documented for reproducibility, but it is not a production deployment package.

