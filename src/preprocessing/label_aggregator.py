"""
Reliability-aware label aggregation with Dirichlet smoothing.
Produces soft labels (probability distributions) and hard labels.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from .data_loader import (
    ENERGY_LEVELS, PERCEIVED_AGES, PERSONALITY_LABELS,
    ORDINAL_ATTRS, CATEGORICAL_ATTRS
)


def compute_global_priors(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """
    Compute global class priors for Dirichlet smoothing.
    
    Args:
        df: Annotations DataFrame
        
    Returns:
        Dictionary mapping attribute names to prior probability arrays
    """
    priors = {}
    
    # energyLevel prior
    energy_counts = df["energyLevel"].value_counts()
    priors["energyLevel"] = np.array([
        energy_counts.get(c, 0) for c in ENERGY_LEVELS
    ], dtype=float)
    priors["energyLevel"] /= priors["energyLevel"].sum()
    
    # perceivedAge prior
    age_counts = df["perceivedAge"].value_counts()
    priors["perceivedAge"] = np.array([
        age_counts.get(c, 0) for c in PERCEIVED_AGES
    ], dtype=float)
    priors["perceivedAge"] /= priors["perceivedAge"].sum()
    
    # Ordinal attributes (treat as 5-class)
    for attr in ORDINAL_ATTRS:
        counts = df[attr].value_counts()
        priors[attr] = np.array([
            counts.get(i, 0) for i in range(1, 6)
        ], dtype=float)
        priors[attr] /= priors[attr].sum()
    
    # Personality (per-label prior probability of presence)
    df_valid = df[~df["personality_missing"]]
    priors["personality"] = np.array([
        df_valid[f"personality_{label}"].mean() 
        for label in PERSONALITY_LABELS
    ])
    
    return priors


def aggregate_categorical(
    df_img: pd.DataFrame,
    attribute: str,
    categories: List[str],
    weights: Dict[str, float],
    prior: np.ndarray,
    beta: float = 1.0,
) -> Tuple[np.ndarray, str]:
    """
    Aggregate categorical ratings using weighted counts and Dirichlet smoothing.
    
    Smoothed probability formula:
        p_k = (weighted_count_k + beta * prior_k) / (sum_weighted_counts + beta)
    
    Args:
        df_img: DataFrame rows for a single image
        attribute: Column name
        categories: Ordered list of category values
        weights: uid -> reliability weight mapping
        prior: Prior probability array (same order as categories)
        beta: Dirichlet smoothing strength (higher = more shrinkage to prior)
        
    Returns:
        Tuple of (soft_probs array, hard_label string)
    """
    n_cats = len(categories)
    weighted_counts = np.zeros(n_cats)
    
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    
    for _, row in df_img.iterrows():
        val = row[attribute]
        if val in cat_to_idx:
            w = weights.get(row["uid"], 1.0)
            weighted_counts[cat_to_idx[val]] += w
    
    total_weight = weighted_counts.sum()
    
    # Dirichlet smoothing: add beta * prior to counts
    smoothed = weighted_counts + beta * prior
    soft_probs = smoothed / smoothed.sum()
    
    hard_label = categories[np.argmax(soft_probs)]
    
    return soft_probs, hard_label


def aggregate_ordinal(
    df_img: pd.DataFrame,
    attribute: str,
    weights: Dict[str, float],
    prior: np.ndarray,
    beta: float = 1.0,
) -> Tuple[np.ndarray, float, int]:
    """
    Aggregate ordinal (1-5) ratings.
    
    Returns both:
    - Soft distribution over 1-5 (for classification loss)
    - Weighted mean (for regression or expected value)
    
    Args:
        df_img: DataFrame rows for a single image
        attribute: Column name
        weights: uid -> reliability weight mapping
        prior: Prior probability array for classes 1-5
        beta: Dirichlet smoothing strength
        
    Returns:
        Tuple of (soft_probs array shape (5,), weighted_mean float, hard_label int)
    """
    # Compute weighted counts per class
    weighted_counts = np.zeros(5)
    weighted_sum = 0.0
    total_weight = 0.0
    
    for _, row in df_img.iterrows():
        val = row[attribute]
        w = weights.get(row["uid"], 1.0)
        idx = int(val) - 1  # Convert 1-5 to 0-4
        weighted_counts[idx] += w
        weighted_sum += w * val
        total_weight += w
    
    # Soft distribution with Dirichlet smoothing
    smoothed = weighted_counts + beta * prior
    soft_probs = smoothed / smoothed.sum()
    
    # Weighted mean
    if total_weight > 0:
        weighted_mean = weighted_sum / total_weight
    else:
        # Fallback to prior mean
        weighted_mean = np.sum(prior * np.arange(1, 6))
    
    # Clamp to valid range
    weighted_mean = np.clip(weighted_mean, 1.0, 5.0)
    
    hard_label = int(np.argmax(soft_probs)) + 1  # Convert back to 1-5
    
    return soft_probs, weighted_mean, hard_label


def aggregate_personality(
    df_img: pd.DataFrame,
    weights: Dict[str, float],
    prior: np.ndarray,
    beta: float = 1.0,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aggregate multi-label personality ratings.
    
    For each label, compute weighted mean presence with smoothing toward prior.
    
    Smoothed probability:
        prob_L = (sum_i w_i * indicator_L_i + beta * prior_L) / (sum_i w_i + beta)
    
    Args:
        df_img: DataFrame rows for a single image  
        weights: uid -> reliability weight mapping
        prior: Prior probability array for each personality label
        beta: Smoothing strength
        threshold: Threshold for hard multi-label decision
        
    Returns:
        Tuple of (soft_probs array, hard_labels binary array)
    """
    # Filter to rows with valid personality
    valid = df_img[~df_img["personality_missing"]]
    
    if len(valid) == 0:
        # No valid ratings: return prior as soft, threshold for hard
        soft_probs = prior.copy()
        hard_labels = (prior >= threshold).astype(float)
        return soft_probs, hard_labels
    
    n_labels = len(PERSONALITY_LABELS)
    weighted_sums = np.zeros(n_labels)
    total_weight = 0.0
    
    for _, row in valid.iterrows():
        w = weights.get(row["uid"], 1.0)
        total_weight += w
        for i, label in enumerate(PERSONALITY_LABELS):
            weighted_sums[i] += w * row[f"personality_{label}"]
    
    # Smoothed probabilities
    soft_probs = (weighted_sums + beta * prior) / (total_weight + beta)
    soft_probs = np.clip(soft_probs, 0.0, 1.0)
    
    hard_labels = (soft_probs >= threshold).astype(float)
    
    return soft_probs, hard_labels


def compute_sample_weights(
    df_disagreement: pd.DataFrame,
    gamma: float = 2.0,
    min_weight: float = 0.2,
    max_weight: float = 2.0,
) -> pd.Series:
    """
    Compute per-image sample weights for training loss weighting.
    
    Formula:
        weight = exp(-gamma * avg_entropy) * log(1 + n_raters)
        
    High disagreement (high entropy) → lower weight
    More raters → modestly higher weight
    
    Args:
        df_disagreement: DataFrame from compute_per_image_disagreement
        gamma: Entropy penalty strength
        min_weight: Minimum weight floor
        max_weight: Maximum weight ceiling
        
    Returns:
        Series of sample weights indexed by imageIndex
    """
    # Compute average entropy across categorical attributes
    entropy_cols = [c for c in df_disagreement.columns if c.endswith("_entropy")]
    avg_entropy = df_disagreement[entropy_cols].mean(axis=1)
    
    # Compute weight
    n_raters = df_disagreement["n_raters"]
    weight = np.exp(-gamma * avg_entropy) * np.log1p(n_raters)
    
    # Normalize to have median ~1.0
    weight = weight / weight.median()
    
    # Clamp to range
    weight = weight.clip(min_weight, max_weight)
    
    return pd.Series(weight.values, index=df_disagreement["imageIndex"])


def aggregate_labels(
    df: pd.DataFrame,
    weights: Dict[str, float],
    priors: Optional[Dict[str, np.ndarray]] = None,
    beta: float = 1.0,
    personality_threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Aggregate all labels for each image using weighted votes and smoothing.
    
    Args:
        df: Annotations DataFrame
        weights: uid -> reliability weight mapping
        priors: Global priors (computed if None)
        beta: Dirichlet smoothing parameter
        personality_threshold: Threshold for multi-label personality
        
    Returns:
        DataFrame with one row per imageIndex containing:
        - imageIndex, imagePath
        - For each categorical/ordinal attr: hard label + soft prob columns
        - For personality: hard multi-hot + soft prob per label
    """
    if priors is None:
        priors = compute_global_priors(df)
    
    images = sorted(df["imageIndex"].unique())
    results = []
    
    for img in images:
        df_img = df[df["imageIndex"] == img]
        
        row = {
            "imageIndex": img,
            "imagePath": df_img["imagePath"].iloc[0],
            "n_raters": len(df_img),
        }
        
        # energyLevel
        probs, hard = aggregate_categorical(
            df_img, "energyLevel", ENERGY_LEVELS, 
            weights, priors["energyLevel"], beta
        )
        row["energyLevel"] = hard
        for i, cat in enumerate(ENERGY_LEVELS):
            row[f"energyLevel_prob_{cat.replace(' ', '_')}"] = probs[i]
        
        # perceivedAge
        probs, hard = aggregate_categorical(
            df_img, "perceivedAge", PERCEIVED_AGES,
            weights, priors["perceivedAge"], beta
        )
        row["perceivedAge"] = hard
        for i, cat in enumerate(PERCEIVED_AGES):
            row[f"perceivedAge_prob_{cat}"] = probs[i]
        
        # Ordinal attributes
        for attr in ORDINAL_ATTRS:
            probs, mean_val, hard = aggregate_ordinal(
                df_img, attr, weights, priors[attr], beta
            )
            row[attr] = hard
            row[f"{attr}_mean"] = mean_val
            for i in range(5):
                row[f"{attr}_prob_{i+1}"] = probs[i]
        
        # Personality
        soft_probs, hard_labels = aggregate_personality(
            df_img, weights, priors["personality"], 
            beta, personality_threshold
        )
        for i, label in enumerate(PERSONALITY_LABELS):
            row[f"personality_{label}"] = int(hard_labels[i])
            row[f"personality_{label}_prob"] = soft_probs[i]
        
        results.append(row)
    
    return pd.DataFrame(results)
