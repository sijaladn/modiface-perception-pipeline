"""
Data quality report generator.
Produces markdown reports with statistics, agreement metrics, and outlier lists.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime

from .data_loader import (
    ENERGY_LEVELS, PERCEIVED_AGES, PERSONALITY_LABELS,
    ORDINAL_ATTRS, CATEGORICAL_ATTRS
)


def generate_data_quality_report(
    df: pd.DataFrame,
    metadata: Dict,
    kappas: Dict[str, float],
    reliability_df: pd.DataFrame,
    disagreement_df: pd.DataFrame,
    output_path: str,
    top_n_outliers: int = 25,
) -> str:
    """
    Generate a comprehensive markdown data quality report.
    
    Args:
        df: Original annotations DataFrame
        metadata: Metadata dict from load_annotations
        kappas: Fleiss' kappa values per attribute
        reliability_df: Annotator reliability DataFrame
        disagreement_df: Per-image disagreement DataFrame
        output_path: Path to write the report
        top_n_outliers: Number of top-disagreed images to list
        
    Returns:
        Markdown string (also written to file)
    """
    lines = []
    
    # Header
    lines.append("# Data Quality Report")
    lines.append(f"\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Dataset Summary
    lines.append("## Dataset Summary\n")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Total annotations | {metadata['n_rows']:,} |")
    lines.append(f"| Unique images | {metadata['n_images']:,} |")
    lines.append(f"| Unique annotators | {metadata['n_annotators']} |")
    lines.append(f"| Avg annotations/image | {metadata['avg_annotations_per_image']:.2f} |")
    lines.append(f"| Personality missing | {metadata['personality_missing_count']:,} ({100*metadata['personality_missing_count']/metadata['n_rows']:.1f}%) |")
    lines.append("")
    
    # Raters per image distribution
    raters_per_img = df.groupby("imageIndex").size()
    lines.append("### Raters per Image Distribution\n")
    lines.append("| Statistic | Value |")
    lines.append("|-----------|-------|")
    lines.append(f"| Min | {raters_per_img.min()} |")
    lines.append(f"| Max | {raters_per_img.max()} |")
    lines.append(f"| Mean | {raters_per_img.mean():.2f} |")
    lines.append(f"| Median | {raters_per_img.median():.1f} |")
    lines.append("")
    
    # Attribute Distributions
    lines.append("## Attribute Distributions\n")
    
    # energyLevel
    lines.append("### energyLevel\n")
    lines.append("| Class | Count | Percentage |")
    lines.append("|-------|-------|------------|")
    energy_counts = df["energyLevel"].value_counts()
    for level in ENERGY_LEVELS:
        count = energy_counts.get(level, 0)
        pct = 100 * count / len(df)
        lines.append(f"| {level} | {count:,} | {pct:.1f}% |")
    lines.append("")
    
    # perceivedAge
    lines.append("### perceivedAge\n")  
    lines.append("| Class | Count | Percentage |")
    lines.append("|-------|-------|------------|")
    age_counts = df["perceivedAge"].value_counts()
    for age in PERCEIVED_AGES:
        count = age_counts.get(age, 0)
        pct = 100 * count / len(df)
        lines.append(f"| {age} | {count:,} | {pct:.1f}% |")
    lines.append("")
    
    # Ordinal attributes
    for attr in ORDINAL_ATTRS:
        lines.append(f"### {attr}\n")
        lines.append("| Value | Count | Percentage |")
        lines.append("|-------|-------|------------|")
        attr_counts = df[attr].value_counts().sort_index()
        for val in range(1, 6):
            count = attr_counts.get(val, 0)
            pct = 100 * count / len(df)
            lines.append(f"| {val} | {count:,} | {pct:.1f}% |")
        lines.append(f"\n**Mean:** {df[attr].mean():.2f}, **Std:** {df[attr].std():.2f}\n")
    
    # Personality
    lines.append("### Personality Labels\n")
    lines.append("| Label | Count | Percentage (of valid) |")
    lines.append("|-------|-------|----------------------|")
    valid_df = df[~df["personality_missing"]]
    for label in PERSONALITY_LABELS:
        count = valid_df[f"personality_{label}"].sum()
        pct = 100 * count / len(valid_df)
        lines.append(f"| {label} | {int(count):,} | {pct:.1f}% |")
    lines.append("")
    
    # Agreement Metrics
    lines.append("## Inter-Annotator Agreement (Fleiss' Kappa)\n")
    lines.append("> Fleiss' κ interpretation: <0 = worse than chance, 0 = chance, 0.01-0.20 = slight, ")
    lines.append("> 0.21-0.40 = fair, 0.41-0.60 = moderate, 0.61-0.80 = substantial, 0.81-1.00 = almost perfect\n")
    
    lines.append("| Attribute | Kappa | Interpretation |")
    lines.append("|-----------|-------|----------------|")
    for attr, kappa in sorted(kappas.items()):
        if pd.isna(kappa):
            interp = "N/A"
        elif kappa < 0:
            interp = "Below chance"
        elif kappa < 0.20:
            interp = "Slight"
        elif kappa < 0.40:
            interp = "Fair"
        elif kappa < 0.60:
            interp = "Moderate"
        elif kappa < 0.80:
            interp = "Substantial"
        else:
            interp = "Almost perfect"
        kappa_str = f"{kappa:.3f}" if not pd.isna(kappa) else "N/A"
        lines.append(f"| {attr} | {kappa_str} | {interp} |")
    lines.append("")
    
    # Annotator Reliability
    lines.append("## Annotator Reliability\n")
    
    # Top reliable annotators
    lines.append("### Top 10 Most Reliable Annotators\n")
    lines.append("| Rank | UID | n_annotations | Weight |")
    lines.append("|------|-----|---------------|--------|")
    top_reliable = reliability_df.nlargest(10, "weight")
    for i, (_, row) in enumerate(top_reliable.iterrows(), 1):
        lines.append(f"| {i} | {row['uid'][:12]}... | {row['n_annotations']} | {row['weight']:.3f} |")
    lines.append("")
    
    # Least reliable / flagged annotators
    lines.append("### Bottom 10 / Flagged Annotators\n")
    lines.append("| Rank | UID | n_annotations | Weight | Flags |")
    lines.append("|------|-----|---------------|--------|-------|")
    bottom_reliable = reliability_df.nsmallest(10, "weight")
    for i, (_, row) in enumerate(bottom_reliable.iterrows(), 1):
        flags = row["flags"] if row["flags"] else "-"
        lines.append(f"| {i} | {row['uid'][:12]}... | {row['n_annotations']} | {row['weight']:.3f} | {flags} |")
    lines.append("")
    
    # Flagged annotators summary
    flagged = reliability_df[reliability_df["flags"] != ""]
    lines.append(f"**Total flagged annotators:** {len(flagged)} / {len(reliability_df)}\n")
    
    # Outlier Images
    lines.append("## Outlier Images (Most Disagreed)\n")
    
    # Per-attribute outliers
    for attr in CATEGORICAL_ATTRS:
        lines.append(f"### {attr} - Top {top_n_outliers} Most Disagreed\n")
        lines.append("| Rank | imageIndex | imagePath | n_raters | Entropy |")
        lines.append("|------|------------|-----------|----------|---------|")
        col = f"{attr}_entropy"
        top_outliers = disagreement_df.nlargest(top_n_outliers, col)
        for i, (_, row) in enumerate(top_outliers.iterrows(), 1):
            path = row["imagePath"][-25:] if len(row["imagePath"]) > 25 else row["imagePath"]
            lines.append(f"| {i} | {row['imageIndex']} | ...{path} | {row['n_raters']} | {row[col]:.3f} |")
        lines.append("")
    
    for attr in ORDINAL_ATTRS:
        lines.append(f"### {attr} - Top {top_n_outliers} Most Disagreed\n")
        lines.append("| Rank | imageIndex | imagePath | n_raters | Std Dev |")
        lines.append("|------|------------|-----------|----------|---------|")
        col = f"{attr}_std"
        top_outliers = disagreement_df.nlargest(top_n_outliers, col)
        for i, (_, row) in enumerate(top_outliers.iterrows(), 1):
            path = row["imagePath"][-25:] if len(row["imagePath"]) > 25 else row["imagePath"]
            lines.append(f"| {i} | {row['imageIndex']} | ...{path} | {row['n_raters']} | {row[col]:.3f} |")
        lines.append("")
    
    lines.append("### Personality - Top {0} Most Disagreed (Jaccard Distance)\n".format(top_n_outliers))
    lines.append("| Rank | imageIndex | imagePath | n_valid | Jaccard Mean |")
    lines.append("|------|------------|-----------|---------|--------------|")
    top_outliers = disagreement_df.nlargest(top_n_outliers, "personality_jaccard_mean")
    for i, (_, row) in enumerate(top_outliers.iterrows(), 1):
        path = row["imagePath"][-25:] if len(row["imagePath"]) > 25 else row["imagePath"]
        lines.append(f"| {i} | {row['imageIndex']} | ...{path} | {int(row['personality_n_valid'])} | {row['personality_jaccard_mean']:.3f} |")
    lines.append("")
    
    # Filtering Recommendations
    lines.append("## Recommended Filtering Thresholds\n")
    lines.append("> These are recommendations only. Filtering is NOT automatically applied.\n")
    lines.append("")
    lines.append("| Filter | Threshold | Affected Items |")
    lines.append("|--------|-----------|----------------|")
    
    # Images with < 2 raters
    low_rater_imgs = (disagreement_df["n_raters"] < 2).sum()
    lines.append(f"| Min raters per image | 2 | {low_rater_imgs} images |")
    
    # High disagreement images (top 5%)
    for attr in CATEGORICAL_ATTRS:
        col = f"{attr}_entropy"
        threshold = disagreement_df[col].quantile(0.95)
        n_affected = (disagreement_df[col] > threshold).sum()
        lines.append(f"| {attr} entropy > {threshold:.2f} (95th %ile) | {threshold:.2f} | {n_affected} images |")
    
    # Low weight annotators
    weight_threshold = reliability_df["weight"].quantile(0.10)
    n_low_weight = (reliability_df["weight"] < weight_threshold).sum()
    lines.append(f"| Annotator weight < {weight_threshold:.2f} (10th %ile) | {weight_threshold:.2f} | {n_low_weight} annotators |")
    
    lines.append("")
    
    # Write to file
    report = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(report)
    
    return report
