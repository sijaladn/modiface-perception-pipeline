#!/usr/bin/env python3
"""
Data visualization script for perception-annotation dataset.

Generates exploratory visualizations including:
- Attribute distributions
- Annotator reliability analysis
- Per-image disagreement patterns
- Correlation matrices
- Fleiss' Kappa comparison

Usage:
    python scripts/visualize_data.py --input_dir data/processed/ --output_dir data/visualizations/
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.data_loader import (
    ENERGY_LEVELS,
    ORDINAL_ATTRS,
    PERCEIVED_AGES,
    PERSONALITY_LABELS,
    load_annotations,
)
from src.preprocessing.agreement_metrics import compute_all_fleiss_kappa


def plot_attribute_distributions(df_raw: pd.DataFrame, output_dir: Path):
    """Plot distributions for all attributes."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Attribute Distributions (Raw Annotations)', fontsize=14, fontweight='bold')
    
    # energyLevel
    ax = axes[0, 0]
    order = ENERGY_LEVELS
    counts = df_raw['energyLevel'].value_counts().reindex(order)
    colors = plt.cm.RdYlGn(np.linspace(0.1, 0.9, len(order)))
    bars = ax.bar(range(len(order)), counts.values, color=colors)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([l.replace(' ', '\n') for l in order], rotation=0, fontsize=9)
    ax.set_title('Energy Level', fontweight='bold')
    ax.set_ylabel('Count')
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, 
                f'{count}', ha='center', fontsize=8)
    
    # perceivedAge
    ax = axes[0, 1]
    order = PERCEIVED_AGES
    counts = df_raw['perceivedAge'].value_counts().reindex(order)
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(order)))
    bars = ax.bar(range(len(order)), counts.values, color=colors)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha='right', fontsize=9)
    ax.set_title('Perceived Age', fontweight='bold')
    ax.set_ylabel('Count')
    
    # Ordinal attributes
    for i, attr in enumerate(ORDINAL_ATTRS):
        ax = axes[0, 2] if i == 0 else axes[1, i-1]
        counts = df_raw[attr].value_counts().sort_index()
        colors = plt.cm.Purples(np.linspace(0.3, 0.9, 5))
        bars = ax.bar(counts.index, counts.values, color=colors)
        ax.set_title(attr.capitalize(), fontweight='bold')
        ax.set_xlabel('Rating (1-5)')
        ax.set_ylabel('Count')
        ax.set_xticks([1, 2, 3, 4, 5])
        mean_val = df_raw[attr].mean()
        ax.axvline(mean_val, color='red', linestyle='--', alpha=0.7, label=f'Mean: {mean_val:.2f}')
        ax.legend(fontsize=8)
    
    # Personality (last subplot)
    ax = axes[1, 2]
    df_valid = df_raw[~df_raw['personality_missing']] if 'personality_missing' in df_raw.columns else df_raw
    personality_counts = []
    for label in PERSONALITY_LABELS:
        col = f'personality_{label}'
        if col in df_valid.columns:
            personality_counts.append(df_valid[col].sum())
        else:
            personality_counts.append(0)
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(PERSONALITY_LABELS)))
    bars = ax.barh(range(len(PERSONALITY_LABELS)), personality_counts, color=colors)
    ax.set_yticks(range(len(PERSONALITY_LABELS)))
    ax.set_yticklabels(PERSONALITY_LABELS)
    ax.set_title('Personality Labels', fontweight='bold')
    ax.set_xlabel('Count')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'attribute_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: attribute_distributions.png")


def plot_annotator_reliability(reliability_df: pd.DataFrame, output_dir: Path):
    """Plot annotator reliability analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Annotator Reliability Analysis', fontsize=14, fontweight='bold')
    
    # Weight distribution
    ax = axes[0, 0]
    weights = reliability_df['weight'].values
    ax.hist(weights, bins=20, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(weights.mean(), color='red', linestyle='--', label=f'Mean: {weights.mean():.2f}')
    ax.axvline(np.median(weights), color='orange', linestyle='--', label=f'Median: {np.median(weights):.2f}')
    ax.set_xlabel('Reliability Weight')
    ax.set_ylabel('Number of Annotators')
    ax.set_title('Reliability Weight Distribution', fontweight='bold')
    ax.legend()
    
    # Weight vs annotations
    ax = axes[0, 1]
    scatter = ax.scatter(reliability_df['n_annotations'], reliability_df['weight'], 
                         c=reliability_df['weight'], cmap='RdYlGn', s=80, alpha=0.7)
    ax.set_xlabel('Number of Annotations')
    ax.set_ylabel('Reliability Weight')
    ax.set_title('Reliability vs. Annotation Count', fontweight='bold')
    plt.colorbar(scatter, ax=ax, label='Weight')
    
    # Flag distribution
    ax = axes[1, 0]
    flagged = (reliability_df['flags'] != '').sum()
    not_flagged = len(reliability_df) - flagged
    colors = ['#e74c3c', '#2ecc71']
    wedges, texts, autotexts = ax.pie([flagged, not_flagged], 
                                       labels=['Flagged', 'Not Flagged'],
                                       colors=colors,
                                       autopct='%1.0f%%',
                                       explode=[0.05, 0],
                                       textprops={'fontsize': 11})
    ax.set_title(f'Flagged Annotators ({flagged}/{len(reliability_df)})', fontweight='bold')
    
    # Top/bottom annotators by weight
    ax = axes[1, 1]
    sorted_df = reliability_df.sort_values('weight', ascending=True)
    bottom_5 = sorted_df.head(5)
    top_5 = sorted_df.tail(5)
    combined = pd.concat([bottom_5, top_5])
    
    y_pos = range(len(combined))
    colors = ['#e74c3c'] * 5 + ['#2ecc71'] * 5
    bars = ax.barh(y_pos, combined['weight'], color=colors, alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{uid[:8]}... ({n})" for uid, n in 
                        zip(combined['uid'], combined['n_annotations'])], fontsize=9)
    ax.set_xlabel('Reliability Weight')
    ax.set_title('Bottom 5 & Top 5 Annotators', fontweight='bold')
    ax.axvline(0.5, color='gray', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'annotator_reliability.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: annotator_reliability.png")


def plot_disagreement_analysis(disagreement_df: pd.DataFrame, output_dir: Path):
    """Plot per-image disagreement analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Per-Image Disagreement Analysis', fontsize=14, fontweight='bold')
    
    # Entropy distributions
    ax = axes[0, 0]
    for attr, color in [('energyLevel', '#3498db'), ('perceivedAge', '#e74c3c')]:
        col = f'{attr}_entropy'
        ax.hist(disagreement_df[col], bins=30, alpha=0.6, label=attr, color=color)
    ax.set_xlabel('Normalized Entropy')
    ax.set_ylabel('Number of Images')
    ax.set_title('Categorical Attribute Entropy', fontweight='bold')
    ax.legend()
    ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5, label='High disagreement threshold')
    
    # Std distributions for ordinal
    ax = axes[0, 1]
    for attr, color in zip(ORDINAL_ATTRS, ['#9b59b6', '#1abc9c', '#f39c12']):
        col = f'{attr}_std'
        ax.hist(disagreement_df[col], bins=30, alpha=0.5, label=attr, color=color)
    ax.set_xlabel('Standard Deviation')
    ax.set_ylabel('Number of Images')
    ax.set_title('Ordinal Attribute Std Dev', fontweight='bold')
    ax.legend()
    
    # Raters per image
    ax = axes[1, 0]
    rater_counts = disagreement_df['n_raters'].value_counts().sort_index()
    bars = ax.bar(rater_counts.index, rater_counts.values, color='steelblue', edgecolor='white')
    ax.set_xlabel('Number of Raters')
    ax.set_ylabel('Number of Images')
    ax.set_title('Raters per Image Distribution', fontweight='bold')
    for bar, count in zip(bars, rater_counts.values):
        if count > 50:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                    f'{count}', ha='center', fontsize=8)
    
    # Personality Jaccard
    ax = axes[1, 1]
    jaccard = disagreement_df['personality_jaccard_mean']
    ax.hist(jaccard, bins=30, color='#8e44ad', edgecolor='white', alpha=0.8)
    ax.set_xlabel('Mean Pairwise Jaccard Distance')
    ax.set_ylabel('Number of Images')
    ax.set_title('Personality Agreement (Jaccard)', fontweight='bold')
    ax.axvline(jaccard.mean(), color='red', linestyle='--', label=f'Mean: {jaccard.mean():.2f}')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'disagreement_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: disagreement_analysis.png")


def plot_kappa_comparison(kappas: dict, output_dir: Path):
    """Plot Fleiss' Kappa comparison across attributes."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Sort by kappa value
    sorted_items = sorted(kappas.items(), key=lambda x: x[1] if not pd.isna(x[1]) else -999)
    attrs = [k for k, v in sorted_items]
    values = [v if not pd.isna(v) else 0 for k, v in sorted_items]
    
    # Color by interpretation
    colors = []
    for v in values:
        if v < 0:
            colors.append('#e74c3c')  # Red - below chance
        elif v < 0.20:
            colors.append('#f39c12')  # Orange - slight
        elif v < 0.40:
            colors.append('#f1c40f')  # Yellow - fair
        elif v < 0.60:
            colors.append('#2ecc71')  # Green - moderate
        else:
            colors.append('#27ae60')  # Dark green - substantial+
    
    bars = ax.barh(range(len(attrs)), values, color=colors, edgecolor='white', alpha=0.85)
    ax.set_yticks(range(len(attrs)))
    ax.set_yticklabels([a.replace('personality_', 'P: ') for a in attrs], fontsize=10)
    ax.set_xlabel("Fleiss' Kappa", fontsize=11)
    ax.set_title("Inter-Annotator Agreement (Fleiss' Kappa)", fontsize=14, fontweight='bold')
    
    # Add reference lines
    ax.axvline(0, color='black', linewidth=0.8)
    ax.axvline(0.20, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(0.40, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(0.60, color='gray', linestyle='--', alpha=0.5)
    
    # Add value labels
    for bar, val in zip(bars, values):
        x_pos = val + 0.01 if val >= 0 else val - 0.04
        ax.text(x_pos, bar.get_y() + bar.get_height()/2, f'{val:.3f}', 
                va='center', fontsize=9)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', label='Below chance (κ < 0)'),
        Patch(facecolor='#f39c12', label='Slight (0 ≤ κ < 0.2)'),
        Patch(facecolor='#f1c40f', label='Fair (0.2 ≤ κ < 0.4)'),
        Patch(facecolor='#2ecc71', label='Moderate+ (κ ≥ 0.4)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fleiss_kappa_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: fleiss_kappa_comparison.png")


def plot_soft_label_heatmap(aggregated_df: pd.DataFrame, output_dir: Path, sample_n: int = 50):
    """Plot heatmap of soft label distributions for a sample of images."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle('Soft Label Distributions (Sample of Images)', fontsize=14, fontweight='bold')
    
    # Sample images with varying disagreement
    sample_df = aggregated_df.sample(n=min(sample_n, len(aggregated_df)), random_state=42)
    sample_df = sample_df.sort_values('imageIndex')
    
    # energyLevel soft labels
    ax = axes[0]
    energy_cols = [f'energyLevel_prob_{e.replace(" ", "_")}' for e in ENERGY_LEVELS]
    energy_data = sample_df[energy_cols].values
    sns.heatmap(energy_data, ax=ax, cmap='YlOrRd', vmin=0, vmax=1,
                xticklabels=[e.replace('_', ' ') for e in ENERGY_LEVELS],
                yticklabels=sample_df['imageIndex'].values,
                cbar_kws={'label': 'Probability'})
    ax.set_xlabel('Energy Level Class')
    ax.set_ylabel('Image Index')
    ax.set_title('Energy Level Soft Labels', fontweight='bold')
    
    # perceivedAge soft labels
    ax = axes[1]
    age_cols = [f'perceivedAge_prob_{a}' for a in PERCEIVED_AGES]
    age_data = sample_df[age_cols].values
    sns.heatmap(age_data, ax=ax, cmap='YlOrRd', vmin=0, vmax=1,
                xticklabels=PERCEIVED_AGES,
                yticklabels=sample_df['imageIndex'].values,
                cbar_kws={'label': 'Probability'})
    ax.set_xlabel('Perceived Age Class')
    ax.set_ylabel('Image Index')
    ax.set_title('Perceived Age Soft Labels', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'soft_label_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: soft_label_heatmap.png")


def plot_personality_cooccurrence(df_raw: pd.DataFrame, output_dir: Path):
    """Plot personality label co-occurrence matrix."""
    # Filter to valid personality rows
    if 'personality_missing' in df_raw.columns:
        df_valid = df_raw[~df_raw['personality_missing']]
    else:
        df_valid = df_raw
    
    # Build co-occurrence matrix
    n_labels = len(PERSONALITY_LABELS)
    cooccur = np.zeros((n_labels, n_labels))
    
    for _, row in df_valid.iterrows():
        present = []
        for i, label in enumerate(PERSONALITY_LABELS):
            col = f'personality_{label}'
            if col in row and row[col] == 1:
                present.append(i)
        
        for i in present:
            for j in present:
                cooccur[i, j] += 1
    
    # Normalize by diagonal (make it a correlation-like matrix)
    diag = np.diag(cooccur).copy()
    diag[diag == 0] = 1
    norm_cooccur = cooccur / np.sqrt(np.outer(diag, diag))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(norm_cooccur, dtype=bool), k=1)
    sns.heatmap(norm_cooccur, ax=ax, annot=True, fmt='.2f', 
                xticklabels=PERSONALITY_LABELS, yticklabels=PERSONALITY_LABELS,
                cmap='coolwarm', center=0, vmin=-0.3, vmax=1,
                mask=mask, square=True,
                cbar_kws={'label': 'Normalized Co-occurrence'})
    ax.set_title('Personality Label Co-occurrence', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'personality_cooccurrence.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: personality_cooccurrence.png")


def plot_sample_weight_analysis(aggregated_df: pd.DataFrame, disagreement_df: pd.DataFrame, output_dir: Path):
    """Plot sample weight analysis."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Sample Weight Analysis', fontsize=14, fontweight='bold')
    
    # Weight distribution
    ax = axes[0]
    weights = aggregated_df['sample_weight']
    ax.hist(weights, bins=30, color='teal', edgecolor='white', alpha=0.8)
    ax.axvline(weights.mean(), color='red', linestyle='--', label=f'Mean: {weights.mean():.2f}')
    ax.axvline(1.0, color='black', linestyle=':', label='Default weight: 1.0')
    ax.set_xlabel('Sample Weight')
    ax.set_ylabel('Number of Images')
    ax.set_title('Sample Weight Distribution', fontweight='bold')
    ax.legend()
    
    # Weight vs entropy
    ax = axes[1]
    merged = aggregated_df.merge(
        disagreement_df[["imageIndex", "energyLevel_entropy", "n_raters"]],
        on="imageIndex",
        suffixes=("", "_disagreement"),
    )
    scatter = ax.scatter(merged['energyLevel_entropy'], merged['sample_weight'], 
                         alpha=0.5, c=merged['n_raters'], cmap='viridis', s=30)
    ax.set_xlabel('Energy Level Entropy')
    ax.set_ylabel('Sample Weight')
    ax.set_title('Weight vs. Disagreement', fontweight='bold')
    plt.colorbar(scatter, ax=ax, label='N Raters')
    
    # Weight vs n_raters
    ax = axes[2]
    ax.scatter(aggregated_df['n_raters'], aggregated_df['sample_weight'], alpha=0.5, color='purple', s=30)
    ax.set_xlabel('Number of Raters')
    ax.set_ylabel('Sample Weight')
    ax.set_title('Weight vs. Rater Count', fontweight='bold')
    
    # Add trend line
    z = np.polyfit(aggregated_df['n_raters'], aggregated_df['sample_weight'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(aggregated_df['n_raters'].min(), aggregated_df['n_raters'].max(), 100)
    ax.plot(x_line, p(x_line), 'r--', alpha=0.7, label='Trend')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'sample_weight_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: sample_weight_analysis.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate data exploration visualizations")
    parser.add_argument("--input_dir", type=str, default="data/processed", help="Input directory with processed files")
    parser.add_argument("--raw_csv", type=str, default="Annotations.csv", help="Raw annotations CSV")
    parser.add_argument("--output_dir", type=str, default="data/visualizations", help="Output directory for plots")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("GENERATING DATA VISUALIZATIONS")
    print("=" * 60)
    
    # Load data
    print("\nLoading data...")
    df_raw, _ = load_annotations(args.raw_csv, validate=True, standardize=True)
    aggregated_df = pd.read_csv(input_dir / 'annotations_aggregated.csv')
    reliability_df = pd.read_csv(input_dir / 'annotator_reliability.csv')
    disagreement_df = pd.read_csv(input_dir / 'disagreement_by_image.csv')
    kappas = compute_all_fleiss_kappa(df_raw)
    
    print(f"\nGenerating visualizations to: {output_dir}")
    
    # Generate all plots
    print("\n[1/7] Attribute distributions...")
    plot_attribute_distributions(df_raw, output_dir)
    
    print("[2/7] Annotator reliability...")
    plot_annotator_reliability(reliability_df, output_dir)
    
    print("[3/7] Disagreement analysis...")
    plot_disagreement_analysis(disagreement_df, output_dir)
    
    print("[4/7] Fleiss' Kappa comparison...")
    plot_kappa_comparison(kappas, output_dir)
    
    print("[5/7] Soft label heatmap...")
    plot_soft_label_heatmap(aggregated_df, output_dir)
    
    print("[6/7] Personality co-occurrence...")
    plot_personality_cooccurrence(df_raw, output_dir)
    
    print("[7/7] Sample weight analysis...")
    plot_sample_weight_analysis(aggregated_df, disagreement_df, output_dir)
    
    print("\n" + "=" * 60)
    print("VISUALIZATION COMPLETE")
    print("=" * 60)
    print(f"\nAll plots saved to: {output_dir.absolute()}")
    print(f"  - attribute_distributions.png")
    print(f"  - annotator_reliability.png")
    print(f"  - disagreement_analysis.png")
    print(f"  - fleiss_kappa_comparison.png")
    print(f"  - soft_label_heatmap.png")
    print(f"  - personality_cooccurrence.png")
    print(f"  - sample_weight_analysis.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
