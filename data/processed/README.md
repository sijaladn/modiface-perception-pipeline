# Processed Data Outputs

This directory documents the generated files produced by the annotation preprocessing pipeline.

## Expected files

- `annotations_aggregated.csv`: one row per image with aggregated hard labels, soft-label probabilities, and sample weights.
- `annotator_reliability.csv`: per-annotator reliability scores and flags derived from leave-one-out agreement analysis.
- `disagreement_by_image.csv`: per-image disagreement metrics used for quality inspection and sample weighting.
- `data_quality_report.md`: a markdown summary of dataset statistics, agreement metrics, and filtering recommendations.

## Aggregated label format

`annotations_aggregated.csv` is the main training input.

- `imageIndex`, `imagePath`, `n_raters`: image metadata.
- `sample_weight`: training weight derived from disagreement and rater coverage.
- `energyLevel`, `perceivedAge`, `confidence`, `professional`, `attractiveness`: aggregated hard labels.
- `*_prob_*`: soft-label probability columns for categorical and ordinal attributes.
- `*_mean`: weighted mean values for ordinal attributes.
- `personality_<label>` and `personality_<label>_prob`: hard and soft outputs for each personality label.

## How the outputs are produced

The preprocessing pipeline performs four steps:

1. Load and validate the raw annotation export.
2. Compute agreement and disagreement metrics.
3. Estimate annotator reliability weights.
4. Aggregate image-level labels with Dirichlet smoothing and sample weighting.

Run the pipeline from the repository root:

```bash
python scripts/preprocess_annotations.py \
  --input_csv Annotations.csv \
  --output_dir data/processed
```
