"""
Unit tests for preprocessing module.
Tests core functionality: Fleiss' Kappa, personality parsing, label aggregation, reliability.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.data_loader import (
    parse_personality_multihot,
    PERSONALITY_LABELS,
)
from src.preprocessing.agreement_metrics import (
    build_fleiss_matrix,
    compute_fleiss_kappa,
    compute_normalized_entropy,
)
from src.preprocessing.label_aggregator import (
    aggregate_categorical,
    aggregate_ordinal,
    aggregate_personality,
)
from src.preprocessing.annotator_reliability import (
    compute_reliability_weights,
)


class TestPersonalityParsing:
    """Test personality multi-hot parsing."""
    
    def test_single_label(self):
        """Single label should produce one-hot vector."""
        result = parse_personality_multihot("Warm")
        expected = np.array([0, 0, 0, 0, 0, 1], dtype=np.float32)  # Warm is last
        np.testing.assert_array_equal(result, expected)
    
    def test_multiple_labels(self):
        """Multiple labels should produce multi-hot vector."""
        result = parse_personality_multihot("Approachable|Trustworthy|Warm")
        expected = np.array([1, 0, 0, 0, 1, 1], dtype=np.float32)
        np.testing.assert_array_equal(result, expected)
    
    def test_missing_returns_zeros(self):
        """Missing/None personality should return all zeros."""
        result_none = parse_personality_multihot(None)
        result_nan = parse_personality_multihot(np.nan)
        result_empty = parse_personality_multihot("")
        
        expected = np.zeros(6, dtype=np.float32)
        np.testing.assert_array_equal(result_none, expected)
        np.testing.assert_array_equal(result_nan, expected)
        np.testing.assert_array_equal(result_empty, expected)
    
    def test_handles_whitespace(self):
        """Should handle labels with extra whitespace."""
        result = parse_personality_multihot("  Warm | Serene  ")
        # Warm (index 5), Serene (index 3)
        assert result[5] == 1  # Warm
        assert result[3] == 1  # Serene
        assert result.sum() == 2
    
    def test_output_shape(self):
        """Output should always be correct shape."""
        for input_val in [None, "", "Warm", "Warm|Serene|Authoritative"]:
            result = parse_personality_multihot(input_val)
            assert result.shape == (len(PERSONALITY_LABELS),)
            assert result.dtype == np.float32


class TestFleissKappa:
    """Test Fleiss' Kappa computation."""
    
    def test_matrix_shape(self):
        """Fleiss matrix should have correct shape."""
        # Create mock data: 3 images, 4 raters each, 5 categories
        df = pd.DataFrame({
            "imageIndex": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            "label": ["A", "A", "B", "A", "B", "B", "B", "C", "A", "B", "C", "D"],
        })
        categories = ["A", "B", "C", "D", "E"]
        
        matrix = build_fleiss_matrix(df, "label", categories)
        
        assert matrix.shape == (3, 5)  # 3 images, 5 categories
    
    def test_matrix_counts_sum_to_raters(self):
        """Each row should sum to number of raters for that image."""
        df = pd.DataFrame({
            "imageIndex": [1, 1, 1, 2, 2, 3, 3, 3, 3, 3],
            "label": ["A", "A", "B", "A", "A", "C", "C", "C", "C", "C"],
        })
        categories = ["A", "B", "C"]
        
        matrix = build_fleiss_matrix(df, "label", categories)
        
        # Image 1: 3 raters, Image 2: 2 raters, Image 3: 5 raters
        expected_sums = [3, 2, 5]
        np.testing.assert_array_equal(matrix.sum(axis=1), expected_sums)
    
    def test_perfect_agreement(self):
        """Perfect agreement should give kappa = 1."""
        # All raters agree on every item
        matrix = np.array([
            [4, 0, 0],  # All 4 raters chose A
            [0, 4, 0],  # All 4 raters chose B
            [0, 0, 4],  # All 4 raters chose C
        ])
        
        kappa = compute_fleiss_kappa(matrix)
        np.testing.assert_almost_equal(kappa, 1.0, decimal=5)
    
    def test_no_agreement(self):
        """Complete disagreement should give kappa near 0 or negative."""
        # Uniform distribution of ratings
        matrix = np.array([
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ])
        
        kappa = compute_fleiss_kappa(matrix)
        # With uniform distribution, kappa should be near 0
        assert kappa < 0.1
    
    def test_kappa_range(self):
        """Kappa should be in [-1, 1] for valid inputs."""
        # Random matrix
        np.random.seed(42)
        matrix = np.random.randint(0, 5, size=(10, 4))
        # Ensure each row has at least 2 ratings
        matrix[:, 0] += 2
        
        kappa = compute_fleiss_kappa(matrix)
        
        assert -1 <= kappa <= 1


class TestSoftLabelNormalization:
    """Test that aggregated soft labels sum to 1."""
    
    def test_categorical_soft_labels_sum_to_one(self):
        """Categorical soft probs should sum to 1."""
        df_img = pd.DataFrame({
            "imageIndex": [1, 1, 1],
            "uid": ["a", "b", "c"],
            "energyLevel": ["Neutral", "Neutral", "Dynamic"],
        })
        categories = ["Very tired", "Tired", "Neutral", "Dynamic", "Energized"]
        weights = {"a": 1.0, "b": 1.0, "c": 1.0}
        prior = np.ones(5) / 5
        
        soft_probs, _ = aggregate_categorical(
            df_img, "energyLevel", categories, weights, prior, beta=1.0
        )
        
        np.testing.assert_almost_equal(soft_probs.sum(), 1.0, decimal=10)
    
    def test_ordinal_soft_labels_sum_to_one(self):
        """Ordinal soft probs should sum to 1."""
        df_img = pd.DataFrame({
            "imageIndex": [1, 1, 1, 1],
            "uid": ["a", "b", "c", "d"],
            "confidence": [3, 4, 3, 5],
        })
        weights = {"a": 1.0, "b": 0.8, "c": 1.0, "d": 0.5}
        prior = np.ones(5) / 5
        
        soft_probs, _, _ = aggregate_ordinal(
            df_img, "confidence", weights, prior, beta=1.0
        )
        
        np.testing.assert_almost_equal(soft_probs.sum(), 1.0, decimal=10)
    
    def test_personality_probs_in_valid_range(self):
        """Personality probabilities should be in [0, 1]."""
        df_img = pd.DataFrame({
            "imageIndex": [1, 1, 1],
            "uid": ["a", "b", "c"],
            "personality_missing": [False, False, False],
            "personality_Approachable": [1, 0, 1],
            "personality_Authoritative": [0, 1, 0],
            "personality_Intimidating": [0, 0, 0],
            "personality_Serene": [1, 1, 1],
            "personality_Trustworthy": [0, 0, 1],
            "personality_Warm": [1, 1, 0],
        })
        weights = {"a": 1.0, "b": 0.9, "c": 0.8}
        prior = np.ones(6) * 0.3  # 30% prior
        
        soft_probs, hard_labels = aggregate_personality(
            df_img, weights, prior, beta=1.0, threshold=0.5
        )
        
        assert all(0 <= p <= 1 for p in soft_probs)
        assert all(h in [0, 1] for h in hard_labels)


class TestReliabilityWeights:
    """Test annotator reliability weight computation."""
    
    def test_weights_in_bounds(self):
        """Reliability weights should be in [0, 1]."""
        # Mock deviation data
        deviations_df = pd.DataFrame({
            "uid": ["a", "b", "c", "d", "e"],
            "email": ["a@x.com", "b@x.com", "c@x.com", "d@x.com", "e@x.com"],
            "n_annotations": [100, 50, 75, 200, 10],
            "confidence_mean_abs_z": [0.5, 1.5, 0.8, 0.3, 2.0],
            "professional_mean_abs_z": [0.4, 1.2, 0.6, 0.4, 1.8],
            "attractiveness_mean_abs_z": [0.6, 1.0, 0.7, 0.2, 1.5],
            "confidence_bias": [0.1, -0.3, 0.0, 0.05, 0.5],
            "professional_bias": [0.0, 0.2, -0.1, 0.0, -0.4],
            "attractiveness_bias": [0.1, 0.0, 0.1, 0.0, 0.3],
            "confidence_z_var": [0.5, 1.0, 0.6, 0.3, 1.5],
            "professional_z_var": [0.4, 0.8, 0.5, 0.2, 1.2],
            "attractiveness_z_var": [0.5, 0.9, 0.6, 0.3, 1.0],
            "energyLevel_disagreement_rate": [0.2, 0.5, 0.3, 0.1, 0.6],
            "perceivedAge_disagreement_rate": [0.25, 0.4, 0.2, 0.15, 0.5],
            "personality_mean_error": [0.15, 0.35, 0.2, 0.1, 0.4],
            "energyLevel_annotator_variance": [0.3, 0.2, 0.4, 0.5, 0.1],
            "perceivedAge_annotator_variance": [0.4, 0.25, 0.35, 0.45, 0.15],
            "confidence_annotator_variance": [1.2, 0.8, 1.0, 1.5, 0.3],
            "professional_annotator_variance": [1.0, 0.5, 0.9, 1.3, 0.2],
            "attractiveness_annotator_variance": [1.1, 0.6, 0.8, 1.2, 0.4],
            "personality_missing_rate": [0.05, 0.1, 0.02, 0.01, 0.6],
        })
        
        reliability_df = compute_reliability_weights(deviations_df, alpha=0.5)
        
        assert all(0 <= w <= 1 for w in reliability_df["weight"])
    
    def test_higher_deviation_lower_weight(self):
        """Annotators with higher deviations should have lower weights."""
        deviations_df = pd.DataFrame({
            "uid": ["good", "bad"],
            "email": ["g@x.com", "b@x.com"],
            "n_annotations": [100, 100],
            "confidence_mean_abs_z": [0.2, 2.0],
            "professional_mean_abs_z": [0.2, 2.0],
            "attractiveness_mean_abs_z": [0.2, 2.0],
            "confidence_bias": [0.0, 0.0],
            "professional_bias": [0.0, 0.0],
            "attractiveness_bias": [0.0, 0.0],
            "confidence_z_var": [0.3, 1.5],
            "professional_z_var": [0.3, 1.5],
            "attractiveness_z_var": [0.3, 1.5],
            "energyLevel_disagreement_rate": [0.1, 0.8],
            "perceivedAge_disagreement_rate": [0.1, 0.7],
            "personality_mean_error": [0.1, 0.5],
            "energyLevel_annotator_variance": [0.5, 0.5],
            "perceivedAge_annotator_variance": [0.5, 0.5],
            "confidence_annotator_variance": [1.5, 1.5],
            "professional_annotator_variance": [1.5, 1.5],
            "attractiveness_annotator_variance": [1.5, 1.5],
            "personality_missing_rate": [0.05, 0.05],
        })
        
        reliability_df = compute_reliability_weights(deviations_df, alpha=0.5)
        
        good_weight = reliability_df[reliability_df["uid"] == "good"]["weight"].values[0]
        bad_weight = reliability_df[reliability_df["uid"] == "bad"]["weight"].values[0]
        
        assert good_weight > bad_weight


class TestNormalizedEntropy:
    """Test normalized entropy computation."""
    
    def test_perfect_agreement(self):
        """All votes for one class should give entropy 0."""
        counts = np.array([10, 0, 0, 0, 0])
        entropy = compute_normalized_entropy(counts)
        assert entropy == 0.0
    
    def test_uniform_distribution(self):
        """Uniform distribution should give entropy 1."""
        counts = np.array([5, 5, 5, 5, 5])
        entropy = compute_normalized_entropy(counts)
        np.testing.assert_almost_equal(entropy, 1.0, decimal=5)
    
    def test_entropy_range(self):
        """Entropy should always be in [0, 1]."""
        for _ in range(100):
            counts = np.random.randint(0, 10, size=5)
            if counts.sum() > 0:
                entropy = compute_normalized_entropy(counts)
                assert 0 <= entropy <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
