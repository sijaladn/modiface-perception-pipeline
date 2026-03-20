"""
Agreement metrics for multi-rater annotation data.
Implements Fleiss' Kappa and per-image disagreement scores.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy.stats import entropy as scipy_entropy

from .data_loader import (
    ENERGY_LEVELS, PERCEIVED_AGES, PERSONALITY_LABELS,
    ORDINAL_ATTRS, CATEGORICAL_ATTRS, parse_personality_multihot
)


def build_fleiss_matrix(
    df: pd.DataFrame,
    attribute: str,
    categories: List[str],
) -> np.ndarray:
    """
    Build the count matrix for Fleiss' Kappa computation.
    
    For each item (image), count how many raters assigned each category.
    Matrix shape: (n_items, n_categories)
    
    Args:
        df: Annotations DataFrame
        attribute: Column name of the attribute
        categories: Ordered list of category values
        
    Returns:
        Count matrix of shape (n_items, n_categories)
        
    Math:
        matrix[i, k] = number of raters who assigned category k to item i
    """
    # Get unique images in consistent order
    images = sorted(df["imageIndex"].unique())
    n_items = len(images)
    n_cats = len(categories)
    
    # Create category to index mapping
    cat_to_idx = {cat: i for i, cat in enumerate(categories)}
    
    # Build count matrix
    matrix = np.zeros((n_items, n_cats), dtype=np.int32)
    
    for img_idx, img in enumerate(images):
        img_data = df[df["imageIndex"] == img]
        for _, row in img_data.iterrows():
            val = row[attribute]
            if val in cat_to_idx:
                matrix[img_idx, cat_to_idx[val]] += 1
    
    return matrix


def compute_fleiss_kappa(count_matrix: np.ndarray) -> float:
    """
    Compute Fleiss' Kappa for multi-rater agreement.
    
    Fleiss' Kappa measures agreement above chance for multiple raters
    assigning categorical ratings to items.
    
    Args:
        count_matrix: Shape (n_items, n_categories), where each row
                      contains counts of ratings per category for that item
                      
    Returns:
        Kappa value in [-1, 1]. 1 = perfect agreement, 0 = chance,
        negative = worse than chance
        
    Math:
        κ = (P̄ - P̄e) / (1 - P̄e)
        
        Where:
        - P̄ = mean proportion of agreeing pairs per item
        - P̄e = expected agreement by chance (from marginal proportions)
        
        For each item i with n_i raters:
        P_i = (Σ_k n_ik² - n_i) / (n_i * (n_i - 1))
        
        Chance agreement:
        p_k = (1/Nn) * Σ_i n_ik  (marginal proportion for category k)
        P̄e = Σ_k p_k²
    """
    N, k = count_matrix.shape  # N items, k categories
    n = count_matrix.sum(axis=1)  # Number of raters per item
    
    # Filter out items with < 2 raters (can't compute pairwise agreement)
    valid_mask = n >= 2
    if valid_mask.sum() == 0:
        return np.nan
    
    count_matrix = count_matrix[valid_mask]
    n = n[valid_mask]
    N = len(n)
    
    # Total number of ratings
    total_n = n.sum()
    
    # Marginal proportions p_k: proportion of all ratings in category k
    p_k = count_matrix.sum(axis=0) / total_n
    
    # Expected agreement by chance
    P_e = (p_k ** 2).sum()
    
    # Observed agreement per item
    # P_i = (sum of n_ik^2 - n_i) / (n_i * (n_i - 1))
    numerator = (count_matrix ** 2).sum(axis=1) - n
    denominator = n * (n - 1)
    
    # Avoid division by zero for items with only 1 rater
    P_i = np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                    where=denominator > 0)
    
    # Mean observed agreement
    P_bar = P_i.mean()
    
    # Fleiss' Kappa
    if P_e == 1:
        # Perfect expected agreement means kappa is undefined
        return 1.0 if P_bar == 1 else np.nan
    
    kappa = (P_bar - P_e) / (1 - P_e)
    return float(kappa)


def compute_normalized_entropy(counts: np.ndarray, eps: float = 1e-10) -> float:
    """
    Compute normalized entropy of a distribution.
    
    Args:
        counts: Count array (will be normalized to probabilities)
        eps: Small constant for numerical stability
        
    Returns:
        Normalized entropy in [0, 1]. 0 = all agree, 1 = maximum disagreement
    """
    counts = np.array(counts, dtype=float)
    total = counts.sum()
    
    if total == 0:
        return 0.0
    
    probs = counts / total
    # Filter out zeros
    probs = probs[probs > 0]
    
    if len(probs) <= 1:
        return 0.0
    
    # Compute entropy and normalize by max entropy (log(n_classes))
    H = scipy_entropy(probs, base=2)
    H_max = np.log2(len(counts))
    
    return H / H_max if H_max > 0 else 0.0


def compute_jaccard_distance(set1: set, set2: set) -> float:
    """
    Compute Jaccard distance between two sets.
    
    Jaccard distance = 1 - Jaccard index = 1 - |A ∩ B| / |A ∪ B|
    
    Args:
        set1, set2: Sets to compare
        
    Returns:
        Distance in [0, 1]. 0 = identical, 1 = completely different
    """
    if len(set1) == 0 and len(set2) == 0:
        return 0.0
    
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    
    return 1.0 - intersection / union


def compute_per_image_disagreement(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute per-image disagreement scores for all attributes.
    
    For each image and attribute, computes:
    - n_raters: Number of annotators
    - For categorical (energyLevel, perceivedAge):
      - entropy: Normalized entropy of vote distribution
      - max_vote_ratio: 1 - (max_vote / n_raters)
    - For ordinal (confidence, professional, attractiveness):
      - std: Standard deviation
      - iqr: Interquartile range
      - range: Max - min
    - For personality (multi-label):
      - jaccard_mean: Mean pairwise Jaccard distance across annotators
      
    Args:
        df: Annotations DataFrame
        
    Returns:
        DataFrame indexed by imageIndex with disagreement scores
    """
    images = sorted(df["imageIndex"].unique())
    results = []
    
    for img in images:
        img_data = df[df["imageIndex"] == img]
        n_raters = len(img_data)
        
        row = {
            "imageIndex": img,
            "imagePath": img_data["imagePath"].iloc[0],
            "n_raters": n_raters,
        }
        
        # Categorical attributes: entropy and max_vote_ratio
        for attr, categories in [("energyLevel", ENERGY_LEVELS), 
                                  ("perceivedAge", PERCEIVED_AGES)]:
            counts = img_data[attr].value_counts()
            count_arr = np.array([counts.get(c, 0) for c in categories])
            
            row[f"{attr}_entropy"] = compute_normalized_entropy(count_arr)
            row[f"{attr}_max_vote_ratio"] = 1 - (count_arr.max() / n_raters) if n_raters > 0 else 0
        
        # Ordinal attributes: std, iqr, range
        for attr in ORDINAL_ATTRS:
            vals = img_data[attr].values
            row[f"{attr}_std"] = np.std(vals) if len(vals) > 1 else 0
            row[f"{attr}_iqr"] = np.percentile(vals, 75) - np.percentile(vals, 25) if len(vals) > 1 else 0
            row[f"{attr}_range"] = vals.max() - vals.min() if len(vals) > 0 else 0
        
        # Personality: mean pairwise Jaccard distance
        personality_sets = []
        for _, r in img_data.iterrows():
            if not r["personality_missing"]:
                present = set(
                    label for label in PERSONALITY_LABELS 
                    if r[f"personality_{label}"] == 1
                )
                personality_sets.append(present)
        
        if len(personality_sets) >= 2:
            # Compute all pairwise distances
            distances = []
            for i in range(len(personality_sets)):
                for j in range(i + 1, len(personality_sets)):
                    distances.append(
                        compute_jaccard_distance(personality_sets[i], personality_sets[j])
                    )
            row["personality_jaccard_mean"] = np.mean(distances)
        else:
            row["personality_jaccard_mean"] = 0.0
        
        row["personality_n_valid"] = len(personality_sets)
        
        results.append(row)
    
    return pd.DataFrame(results)


def compute_all_fleiss_kappa(df: pd.DataFrame) -> Dict[str, float]:
    """
    Compute Fleiss' Kappa for all attributes.
    
    For personality, computes per-label kappa (binary: present vs absent).
    
    Args:
        df: Annotations DataFrame
        
    Returns:
        Dictionary mapping attribute names to kappa values
    """
    kappas = {}
    
    # Categorical attributes
    for attr, categories in [("energyLevel", ENERGY_LEVELS), 
                              ("perceivedAge", PERCEIVED_AGES)]:
        matrix = build_fleiss_matrix(df, attr, categories)
        kappas[attr] = compute_fleiss_kappa(matrix)
    
    # Ordinal attributes treated as 5-class nominal
    ordinal_cats = [str(i) for i in range(1, 6)]
    for attr in ORDINAL_ATTRS:
        # Convert to string for category matching
        df_copy = df.copy()
        df_copy[attr] = df_copy[attr].astype(str)
        matrix = build_fleiss_matrix(df_copy, attr, ordinal_cats)
        kappas[attr] = compute_fleiss_kappa(matrix)
    
    # Personality: per-label binary kappa
    # Filter to rows with non-missing personality
    df_valid = df[~df["personality_missing"]]
    
    for label in PERSONALITY_LABELS:
        col = f"personality_{label}"
        # Binary: 0 or 1
        df_copy = df_valid.copy()
        df_copy["_binary"] = df_copy[col].astype(int).astype(str)
        matrix = build_fleiss_matrix(df_copy, "_binary", ["0", "1"])
        kappas[f"personality_{label}"] = compute_fleiss_kappa(matrix)
    
    return kappas
