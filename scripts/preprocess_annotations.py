#!/usr/bin/env python3
"""
Preprocessing script for perception-annotation dataset.

Loads raw Annotations.csv, computes agreement metrics and annotator reliability,
aggregates labels with Dirichlet smoothing, and generates quality reports.

Usage:
    python scripts/preprocess_annotations.py \
        --input_csv Annotations.csv \
        --output_dir data/processed/ \
        --dirichlet_beta 1.0 \
        --reliability_alpha 0.5 \
        --personality_threshold 0.5

Outputs:
    - annotations_aggregated.csv: Aggregated labels (hard + soft) per image
    - annotator_reliability.csv: Reliability scores per annotator
    - disagreement_by_image.csv: Per-image disagreement metrics
    - data_quality_report.md: Comprehensive statistics and outlier report
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.preprocessing.data_loader import (
    load_annotations,
    PERSONALITY_LABELS,
)
from src.preprocessing.agreement_metrics import (
    compute_all_fleiss_kappa,
    compute_per_image_disagreement,
)
from src.preprocessing.annotator_reliability import (
    compute_annotator_deviations,
    compute_reliability_weights,
    get_annotator_weights_dict,
)
from src.preprocessing.label_aggregator import (
    aggregate_labels,
    compute_sample_weights,
    compute_global_priors,
)
from src.preprocessing.report_generator import generate_data_quality_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess perception annotations with agreement metrics and label aggregation"
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        default="Annotations.csv",
        help="Path to raw Annotations.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/processed",
        help="Output directory for processed files",
    )
    parser.add_argument(
        "--dirichlet_beta",
        type=float,
        default=1.0,
        help="Dirichlet smoothing parameter (higher = more shrinkage to prior)",
    )
    parser.add_argument(
        "--reliability_alpha",
        type=float,
        default=0.5,
        help="Reliability weight decay parameter (higher = more aggressive downweighting)",
    )
    parser.add_argument(
        "--personality_threshold",
        type=float,
        default=0.5,
        help="Threshold for multi-label personality hard labels",
    )
    parser.add_argument(
        "--top_n_outliers",
        type=int,
        default=25,
        help="Number of top outlier images to report per attribute",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("PREPROCESSING PERCEPTION ANNOTATIONS")
    print("=" * 60)
    
    # Step 1: Load and validate data
    print("\n[1/6] Loading and validating data...")
    df, metadata = load_annotations(args.input_csv, validate=True, standardize=True)
    print(f"  Loaded {metadata['n_rows']:,} annotations")
    print(f"  {metadata['n_images']:,} unique images")
    print(f"  {metadata['n_annotators']} unique annotators")
    print(f"  {metadata['avg_annotations_per_image']:.2f} avg annotations/image")
    
    if metadata.get("schema_errors"):
        print(f"  Schema warnings: {metadata['schema_errors']}")
    
    # Step 2: Compute agreement metrics
    print("\n[2/6] Computing inter-annotator agreement (Fleiss' Kappa)...")
    kappas = compute_all_fleiss_kappa(df)
    
    print("  Kappa values:")
    for attr, kappa in sorted(kappas.items()):
        kappa_str = f"{kappa:.3f}" if not pd.isna(kappa) else "N/A"
        print(f"    {attr}: {kappa_str}")
    
    # Step 3: Compute per-image disagreement
    print("\n[3/6] Computing per-image disagreement scores...")
    disagreement_df = compute_per_image_disagreement(df)
    print(f"  Computed disagreement for {len(disagreement_df)} images")
    
    # Save disagreement
    disagreement_path = output_dir / "disagreement_by_image.csv"
    disagreement_df.to_csv(disagreement_path, index=False)
    print(f"  Saved: {disagreement_path}")
    
    # Step 4: Compute annotator reliability
    print("\n[4/6] Computing annotator reliability scores...")
    deviations_df = compute_annotator_deviations(df)
    reliability_df = compute_reliability_weights(
        deviations_df,
        alpha=args.reliability_alpha,
    )
    
    weights = get_annotator_weights_dict(reliability_df)
    
    n_flagged = (reliability_df["flags"] != "").sum()
    print(f"  {len(reliability_df)} annotators scored")
    print(f"  {n_flagged} annotators flagged")
    print(f"  Weight range: [{reliability_df['weight'].min():.3f}, {reliability_df['weight'].max():.3f}]")
    
    # Save reliability
    reliability_path = output_dir / "annotator_reliability.csv"
    reliability_df.to_csv(reliability_path, index=False)
    print(f"  Saved: {reliability_path}")
    
    # Step 5: Aggregate labels
    print("\n[5/6] Aggregating labels with Dirichlet smoothing...")
    priors = compute_global_priors(df)
    
    aggregated_df = aggregate_labels(
        df,
        weights=weights,
        priors=priors,
        beta=args.dirichlet_beta,
        personality_threshold=args.personality_threshold,
    )
    
    # Add sample weights
    sample_weights = compute_sample_weights(disagreement_df)
    aggregated_df["sample_weight"] = aggregated_df["imageIndex"].map(sample_weights)
    
    print(f"  Aggregated {len(aggregated_df)} images")
    print(f"  Sample weight range: [{aggregated_df['sample_weight'].min():.3f}, {aggregated_df['sample_weight'].max():.3f}]")
    
    # Verify soft labels sum to 1
    energy_cols = [c for c in aggregated_df.columns if c.startswith("energyLevel_prob_")]
    energy_sums = aggregated_df[energy_cols].sum(axis=1)
    assert np.allclose(energy_sums, 1.0), "energyLevel soft probs don't sum to 1!"
    print("  ✓ Soft label normalization verified")
    
    # Save aggregated
    aggregated_path = output_dir / "annotations_aggregated.csv"
    aggregated_df.to_csv(aggregated_path, index=False)
    print(f"  Saved: {aggregated_path}")
    
    # Step 6: Generate report
    print("\n[6/6] Generating data quality report...")
    report_path = output_dir / "data_quality_report.md"
    generate_data_quality_report(
        df=df,
        metadata=metadata,
        kappas=kappas,
        reliability_df=reliability_df,
        disagreement_df=disagreement_df,
        output_path=str(report_path),
        top_n_outliers=args.top_n_outliers,
    )
    print(f"  Saved: {report_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"\nOutputs saved to: {output_dir.absolute()}")
    print("  - annotations_aggregated.csv")
    print("  - annotator_reliability.csv")
    print("  - disagreement_by_image.csv")
    print("  - data_quality_report.md")
    
    # Print key metrics
    print("\nKey Metrics:")
    print(f"  Overall mean Kappa: {np.nanmean(list(kappas.values())):.3f}")
    print(f"  Mean annotator weight: {reliability_df['weight'].mean():.3f}")
    print(f"  Mean sample weight: {aggregated_df['sample_weight'].mean():.3f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
