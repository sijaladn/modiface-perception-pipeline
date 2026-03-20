"""
Annotator reliability scoring using leave-one-out consensus.
Computes per-annotator deviation scores and reliability weights.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

from .data_loader import (
    ENERGY_LEVELS, PERCEIVED_AGES, PERSONALITY_LABELS,
    ORDINAL_ATTRS, CATEGORICAL_ATTRS
)


def compute_leave_one_out_consensus(
    df: pd.DataFrame,
    image_idx: int,
    uid: str,
    attribute: str,
    attr_type: str,
) -> Tuple[Optional[float], int]:
    """
    Compute consensus for an image excluding one annotator.
    
    Args:
        df: Full annotations DataFrame
        image_idx: Image index
        uid: Annotator to exclude
        attribute: Attribute column name
        attr_type: 'ordinal', 'categorical', or 'personality'
        
    Returns:
        Tuple of (consensus_value, n_other_raters)
        - For ordinal: median of other raters
        - For categorical: mode index (or -1 if no others)
        - For personality: list of probabilities per label
    """
    img_data = df[(df["imageIndex"] == image_idx) & (df["uid"] != uid)]
    n_others = len(img_data)
    
    if n_others == 0:
        return None, 0
    
    if attr_type == "ordinal":
        # Use trimmed mean for robustness (trim 10% on each end if enough raters)
        vals = img_data[attribute].values
        if len(vals) >= 5:
            # Trim 10%
            trim_n = max(1, int(len(vals) * 0.1))
            vals = np.sort(vals)[trim_n:-trim_n] if trim_n > 0 else vals
        return float(np.median(vals)), n_others
    
    elif attr_type == "categorical":
        # Mode (most common value)
        mode = img_data[attribute].mode()
        return mode.iloc[0] if len(mode) > 0 else None, n_others
    
    elif attr_type == "personality":
        # Mean probability per label (from non-missing rows)
        valid = img_data[~img_data["personality_missing"]]
        if len(valid) == 0:
            return None, 0
        probs = []
        for label in PERSONALITY_LABELS:
            col = f"personality_{label}"
            probs.append(valid[col].mean())
        return probs, len(valid)
    
    return None, n_others


def compute_annotator_deviations(
    df: pd.DataFrame,
    eps: float = 1e-6,
) -> pd.DataFrame:
    """
    Compute deviations for each annotator from leave-one-out consensus.
    
    For ordinal attributes:
        z = (rating - consensus) / (std_others + eps)
        Track: mean |z|, mean signed z (bias), variance of z
        
    For categorical attributes:
        disagreement = 1 if rating != mode of others, else 0
        Track: disagreement rate
        
    For personality:
        error = sum of |annotator_presence - consensus_prob| per label
        Track: mean error
        
    Args:
        df: Annotations DataFrame
        eps: Small constant for numerical stability
        
    Returns:
        DataFrame with one row per annotator containing deviation metrics
    """
    annotators = df["uid"].unique()
    results = []
    
    for uid in annotators:
        uid_data = df[df["uid"] == uid]
        n_annotations = len(uid_data)
        
        row = {
            "uid": uid,
            "email": uid_data["email"].iloc[0],
            "n_annotations": n_annotations,
        }
        
        # Track deviations per attribute
        ordinal_z_scores = {attr: [] for attr in ORDINAL_ATTRS}
        categorical_disagreements = {attr: [] for attr in CATEGORICAL_ATTRS}
        personality_errors = []
        
        for _, ann in uid_data.iterrows():
            img_idx = ann["imageIndex"]
            
            # Ordinal attributes
            for attr in ORDINAL_ATTRS:
                rating = ann[attr]
                consensus, n_others = compute_leave_one_out_consensus(
                    df, img_idx, uid, attr, "ordinal"
                )
                
                if consensus is not None and n_others >= 1:
                    # Compute std of others
                    others = df[(df["imageIndex"] == img_idx) & (df["uid"] != uid)][attr]
                    std_others = others.std() if len(others) > 1 else 1.0
                    z = (rating - consensus) / (std_others + eps)
                    ordinal_z_scores[attr].append(z)
            
            # Categorical attributes
            for attr in CATEGORICAL_ATTRS:
                rating = ann[attr]
                consensus, n_others = compute_leave_one_out_consensus(
                    df, img_idx, uid, attr, "categorical"
                )
                
                if consensus is not None:
                    disagreement = 1 if rating != consensus else 0
                    categorical_disagreements[attr].append(disagreement)
            
            # Personality
            if not ann["personality_missing"]:
                consensus_probs, n_others = compute_leave_one_out_consensus(
                    df, img_idx, uid, None, "personality"
                )
                
                if consensus_probs is not None:
                    # Compute absolute error
                    error = 0.0
                    for i, label in enumerate(PERSONALITY_LABELS):
                        annotator_val = ann[f"personality_{label}"]
                        error += abs(annotator_val - consensus_probs[i])
                    personality_errors.append(error / len(PERSONALITY_LABELS))
        
        # Aggregate ordinal metrics
        for attr in ORDINAL_ATTRS:
            zs = ordinal_z_scores[attr]
            if len(zs) > 0:
                row[f"{attr}_mean_abs_z"] = np.mean(np.abs(zs))
                row[f"{attr}_bias"] = np.mean(zs)  # Systematic bias
                row[f"{attr}_z_var"] = np.var(zs)
            else:
                row[f"{attr}_mean_abs_z"] = 0.0
                row[f"{attr}_bias"] = 0.0
                row[f"{attr}_z_var"] = 0.0
        
        # Aggregate categorical metrics
        for attr in CATEGORICAL_ATTRS:
            disag = categorical_disagreements[attr]
            row[f"{attr}_disagreement_rate"] = np.mean(disag) if len(disag) > 0 else 0.0
        
        # Aggregate personality metrics
        row["personality_mean_error"] = np.mean(personality_errors) if len(personality_errors) > 0 else 0.0
        
        # Detect low-effort annotators
        # 1. Low variance: always picking same class
        for attr in CATEGORICAL_ATTRS:
            attr_vals = uid_data[attr]
            row[f"{attr}_annotator_variance"] = len(attr_vals.unique()) / len(attr_vals) if len(attr_vals) > 0 else 0
        
        for attr in ORDINAL_ATTRS:
            row[f"{attr}_annotator_variance"] = uid_data[attr].var() if len(uid_data) > 1 else 0.0
        
        # 2. High missingness (personality)
        personality_missing_rate = uid_data["personality_missing"].mean()
        row["personality_missing_rate"] = personality_missing_rate
        
        results.append(row)
    
    return pd.DataFrame(results)


def compute_reliability_weights(
    deviations_df: pd.DataFrame,
    alpha: float = 0.5,
    low_variance_threshold: float = 0.1,
    high_missing_threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Convert deviation scores into reliability weights.
    
    Weight formula: w = exp(-alpha * composite_score)
    
    Composite score aggregates:
    - Mean absolute z-scores for ordinal attributes
    - Disagreement rates for categorical attributes
    - Personality error
    
    Low-effort annotators (low variance or high missingness) get additional penalty.
    
    Args:
        deviations_df: DataFrame from compute_annotator_deviations
        alpha: Decay parameter (higher = more aggressive downweighting)
        low_variance_threshold: Flag annotators with variance below this
        high_missing_threshold: Flag annotators with missing rate above this
        
    Returns:
        DataFrame with reliability weights and flags
    """
    df = deviations_df.copy()
    
    # Compute composite score
    scores = []
    for _, row in df.iterrows():
        # Average absolute z-scores across ordinal attributes
        ordinal_score = np.mean([
            row[f"{attr}_mean_abs_z"] for attr in ORDINAL_ATTRS
        ])
        
        # Average disagreement rates for categorical
        categorical_score = np.mean([
            row[f"{attr}_disagreement_rate"] for attr in CATEGORICAL_ATTRS
        ])
        
        # Personality error
        personality_score = row["personality_mean_error"]
        
        # Composite: weighted average (equal weights)
        composite = (ordinal_score + categorical_score + personality_score) / 3
        scores.append(composite)
    
    df["composite_score"] = scores
    
    # Normalize scores to [0, 1] range for stable exponential
    score_min = df["composite_score"].min()
    score_max = df["composite_score"].max()
    if score_max > score_min:
        df["normalized_score"] = (df["composite_score"] - score_min) / (score_max - score_min)
    else:
        df["normalized_score"] = 0.0
    
    # Compute base weight
    df["weight"] = np.exp(-alpha * df["normalized_score"] * 3)  # Scale factor for alpha interpretation
    
    # Detect and flag low-effort annotators
    flags = []
    for _, row in df.iterrows():
        flag_reasons = []
        
        # Low variance check
        low_var_attrs = []
        for attr in CATEGORICAL_ATTRS:
            if row[f"{attr}_annotator_variance"] < low_variance_threshold:
                low_var_attrs.append(attr)
        for attr in ORDINAL_ATTRS:
            if row[f"{attr}_annotator_variance"] < 0.5:  # Std dev < 0.5 is very low
                low_var_attrs.append(attr)
        
        if len(low_var_attrs) >= 2:
            flag_reasons.append(f"low_variance:{','.join(low_var_attrs)}")
        
        # High missingness
        if row["personality_missing_rate"] > high_missing_threshold:
            flag_reasons.append("high_personality_missing")
        
        # Extreme disagreement (top 10% of composite score would be flagged separately)
        if row["normalized_score"] > 0.8:
            flag_reasons.append("high_disagreement")
        
        flags.append("|".join(flag_reasons) if flag_reasons else "")
    
    df["flags"] = flags
    
    # Apply additional penalty for flagged annotators
    for i, flag in enumerate(flags):
        if flag:
            n_issues = len(flag.split("|"))
            df.loc[df.index[i], "weight"] *= (0.7 ** n_issues)
    
    # Ensure weights are in [0, 1]
    df["weight"] = df["weight"].clip(0.0, 1.0)
    
    return df


def get_annotator_weights_dict(reliability_df: pd.DataFrame) -> Dict[str, float]:
    """Extract uid -> weight mapping for use in aggregation."""
    return dict(zip(reliability_df["uid"], reliability_df["weight"]))
