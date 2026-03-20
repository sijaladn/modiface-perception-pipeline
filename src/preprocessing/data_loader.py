"""
Data loading and schema validation for Annotations.csv.
Provides utilities for parsing and standardizing annotation data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Set, Tuple

# Canonical label sets for validation and ordering
ENERGY_LEVELS = ["Very tired", "Tired", "Neutral", "Dynamic", "Energized"]
PERCEIVED_AGES = ["18-25", "25-35", "35-45", "45-50", "50-60", "60-70", "70+"]
PERSONALITY_LABELS = ["Approachable", "Authoritative", "Intimidating", "Serene", "Trustworthy", "Warm"]
ORDINAL_ATTRS = ["confidence", "professional", "attractiveness"]
CATEGORICAL_ATTRS = ["energyLevel", "perceivedAge"]

# Expected schema
EXPECTED_COLUMNS = {
    "id": str,
    "uid": str,
    "email": str,
    "imageIndex": int,
    "imagePath": str,
    "confidence": int,
    "energyLevel": str,
    "professional": int,
    "personality": str,
    "perceivedAge": str,
    "attractiveness": int,
    "updatedAt": str,
}


def validate_schema(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate DataFrame schema against expected columns and types.
    
    Args:
        df: Raw annotations DataFrame
        
    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors = []
    
    # Check for missing columns
    missing_cols = set(EXPECTED_COLUMNS.keys()) - set(df.columns)
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")
    
    # Check for unexpected columns (warning only)
    extra_cols = set(df.columns) - set(EXPECTED_COLUMNS.keys())
    if extra_cols:
        errors.append(f"Unexpected columns (warning): {extra_cols}")
    
    # Validate ordinal ranges
    for attr in ORDINAL_ATTRS:
        if attr in df.columns:
            valid_range = df[attr].between(1, 5)
            invalid_count = (~valid_range).sum()
            if invalid_count > 0:
                errors.append(f"{attr} has {invalid_count} values outside [1,5]")
    
    # Validate categorical values
    if "energyLevel" in df.columns:
        invalid = ~df["energyLevel"].isin(ENERGY_LEVELS)
        if invalid.any():
            bad_vals = df.loc[invalid, "energyLevel"].unique()[:5]
            errors.append(f"Invalid energyLevel values: {bad_vals}")
    
    if "perceivedAge" in df.columns:
        invalid = ~df["perceivedAge"].isin(PERCEIVED_AGES)
        if invalid.any():
            bad_vals = df.loc[invalid, "perceivedAge"].unique()[:5]
            errors.append(f"Invalid perceivedAge values: {bad_vals}")
    
    return len(errors) == 0 or all("warning" in e.lower() for e in errors), errors


def standardize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize categorical values: trim whitespace, consistent casing.
    
    Args:
        df: Raw annotations DataFrame
        
    Returns:
        DataFrame with standardized categorical values
    """
    df = df.copy()
    
    # Trim whitespace from string columns
    str_cols = df.select_dtypes(include=["object"]).columns
    for col in str_cols:
        df[col] = df[col].str.strip()
    
    # Fix common typos/variations in energyLevel
    energy_map = {
        "very tired": "Very tired",
        "verytired": "Very tired",
        "tired": "Tired",
        "neutral": "Neutral",
        "dynamic": "Dynamic",
        "energized": "Energized",
    }
    if "energyLevel" in df.columns:
        df["energyLevel"] = df["energyLevel"].str.strip().replace(energy_map)
    
    return df


def parse_personality_multihot(
    personality_str: Optional[str],
    labels: List[str] = PERSONALITY_LABELS
) -> np.ndarray:
    """
    Parse personality string ("|" separated) into multi-hot vector.
    
    Args:
        personality_str: Pipe-separated personality labels or None/NaN
        labels: Ordered list of valid personality labels
        
    Returns:
        Binary numpy array of shape (len(labels),) with 1s for present labels
        
    Example:
        >>> parse_personality_multihot("Warm|Trustworthy")
        array([0, 0, 0, 0, 1, 1])  # Trustworthy and Warm are at indices 4 and 5
    """
    multihot = np.zeros(len(labels), dtype=np.float32)
    
    if pd.isna(personality_str) or personality_str == "":
        return multihot  # All zeros for missing
    
    present = set(p.strip() for p in str(personality_str).split("|"))
    for i, label in enumerate(labels):
        if label in present:
            multihot[i] = 1.0
    
    return multihot


def parse_all_personality(
    df: pd.DataFrame,
    labels: List[str] = PERSONALITY_LABELS
) -> np.ndarray:
    """
    Parse personality column for entire DataFrame into multi-hot matrix.
    
    Args:
        df: Annotations DataFrame with 'personality' column
        labels: Ordered list of valid personality labels
        
    Returns:
        Binary numpy array of shape (n_rows, len(labels))
    """
    return np.vstack([
        parse_personality_multihot(p, labels) 
        for p in df["personality"]
    ])


def load_annotations(
    csv_path: str,
    validate: bool = True,
    standardize: bool = True
) -> Tuple[pd.DataFrame, Dict]:
    """
    Load and preprocess Annotations.csv.
    
    Args:
        csv_path: Path to the annotations CSV file
        validate: Whether to validate schema
        standardize: Whether to standardize categorical values
        
    Returns:
        Tuple of (processed DataFrame, metadata dict)
        
    Raises:
        ValueError: If schema validation fails with critical errors
    """
    # Load CSV
    df = pd.read_csv(csv_path)
    
    metadata = {
        "n_rows": len(df),
        "n_images": df["imageIndex"].nunique(),
        "n_annotators": df["uid"].nunique(),
        "avg_annotations_per_image": len(df) / df["imageIndex"].nunique(),
    }
    
    # Validate schema
    if validate:
        is_valid, errors = validate_schema(df)
        metadata["schema_errors"] = errors
        if not is_valid:
            raise ValueError(f"Schema validation failed: {errors}")
    
    # Standardize categories
    if standardize:
        df = standardize_categories(df)
    
    # Add parsed personality columns for convenience
    personality_matrix = parse_all_personality(df)
    for i, label in enumerate(PERSONALITY_LABELS):
        df[f"personality_{label}"] = personality_matrix[:, i]
    
    # Mark rows with missing personality
    df["personality_missing"] = df["personality"].isna() | (df["personality"] == "")
    
    # Compute missingness stats
    metadata["missingness"] = df.isnull().sum().to_dict()
    metadata["personality_missing_count"] = df["personality_missing"].sum()
    
    return df, metadata


def get_raters_per_image(df: pd.DataFrame) -> pd.Series:
    """Get count of raters per imageIndex."""
    return df.groupby("imageIndex").size()


def get_images_per_rater(df: pd.DataFrame) -> pd.Series:
    """Get count of images rated per annotator uid."""
    return df.groupby("uid").size()
