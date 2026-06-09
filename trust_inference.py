"""
Trust Model Inference Module

This module provides the inference interface for the trust/reliability classification model.
It loads a trained Logistic Regression model with MiniLM embeddings and provides
a function to classify financial news articles into trust categories
(HIGH, MEDIUM, LOW) and map to numerical trust scores.

Key difference from Horizon: This model takes both TEXT and SOURCE as inputs,
concatenates them, and then generates embeddings. This allows the model to
properly evaluate the reliability based on source credibility.

This module is designed to replace the heuristic trust placeholder in the
main feature extraction pipeline.

Usage:
    from trust_inference import TrustClassifier
    
    classifier = TrustClassifier(
        model_path="models/trust_model_artifacts/trust_logistic_regression.joblib",
        encoder_path="models/trust_model_artifacts/trust_label_encoder.joblib",
    )
    
    trust_value = classifier.predict("Reuters reports record earnings", "Reuters")
    # Returns: 1.0 (HIGH), 0.5 (MEDIUM), or 0.0 (LOW)
"""

import os
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import joblib
from sentence_transformers import SentenceTransformer


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Mapping from class label to numerical value
TRUST_TO_VALUE = {
    "HIGH": 1.0,
    "MEDIUM": 0.5,
    "LOW": 0.0,
}

# Default value for edge cases (skeptical/neutral)
DEFAULT_TRUST_VALUE = 0.5  # MEDIUM is neutral default


class TrustClassifier:
    """
    Trust/reliability classification model for financial news articles.

    This class encapsulates the inference pipeline:
    1. Load pre-trained MiniLM embedding model
    2. Load pre-trained Logistic Regression classifier
    3. Concatenate source and text (critical for trust evaluation)
    4. Embed concatenated input
    5. Predict trust class
    6. Map to numerical value
    """

    def __init__(
        self,
        model_path: str,
        encoder_path: str,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
    ):
        """
        Initialize the trust classifier.

        Args:
            model_path: Path to the saved Logistic Regression model (joblib file)
            encoder_path: Path to the saved LabelEncoder (joblib file)
            embedding_model_name: Name of the SentenceTransformer model to use
            device: Device to run embeddings on ("cpu" or "cuda")

        Raises:
            FileNotFoundError: If model or encoder files don't exist
        """
        self.model_path = Path(model_path)
        self.encoder_path = Path(encoder_path)
        self.embedding_model_name = embedding_model_name
        self.device = device

        # Validate files exist
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        if not self.encoder_path.exists():
            raise FileNotFoundError(f"Encoder file not found: {self.encoder_path}")

        # Load models
        logger.info(f"Loading embedding model: {embedding_model_name}")
        self.embedding_model = SentenceTransformer(
            embedding_model_name,
            device=device,
        )

        logger.info(f"Loading classifier from {model_path}")
        self.classifier = joblib.load(model_path)

        logger.info(f"Loading label encoder from {encoder_path}")
        self.label_encoder = joblib.load(encoder_path)

        logger.info("Trust classifier initialized successfully")
        logger.info(f"Classes: {self.label_encoder.classes_}")

    def _preprocess_input(self, text: Optional[str], source: Optional[str]) -> Optional[str]:
        """
        Preprocess by concatenating source and text.

        This is critical for trust modeling because the source is a major signal
        for evaluating factual reliability.

        Args:
            text: The news article text
            source: The news source/publisher

        Returns:
            Concatenated string "Source: {source} | Text: {text}" or None if invalid
        """
        # Handle edge cases
        if text is None or not isinstance(text, str):
            return None
        if source is None or not isinstance(source, str):
            return None

        text = text.strip()
        source = source.strip()

        if not text or not source:
            return None

        return f"Source: {source} | Text: {text}"

    def predict(self, text: Optional[str], source: Optional[str]) -> float:
        """
        Predict the trust/reliability value for a financial news article.

        Args:
            text: The news article text to classify
            source: The news source/publisher (e.g., "Reuters", "Reddit Post")

        Returns:
            Numerical trust value:
            - 1.0 (HIGH): Official, highly factual, tier-1 verified
            - 0.5 (MEDIUM): Secondary reporting, credible but unverified
            - 0.0 (LOW): Speculative, unverified, sensationalist

        Example:
            >>> classifier = TrustClassifier(...)
            >>> value = classifier.predict("Apple earnings report", "SEC Filing")
            >>> print(value)  # 1.0 (HIGH trust)
            
            >>> value = classifier.predict("Apple secret project", "Reddit Post")
            >>> print(value)  # 0.0 (LOW trust)
        """
        # Handle edge cases
        preprocessed = self._preprocess_input(text, source)

        if preprocessed is None:
            logger.warning(
                f"Invalid input (text type: {type(text)}, source type: {type(source)}), "
                f"returning default"
            )
            return DEFAULT_TRUST_VALUE

        try:
            # Generate embedding
            embedding = self.embedding_model.encode(
                preprocessed,
                convert_to_numpy=True,
            )

            # Predict class
            predicted_class_idx = self.classifier.predict([embedding])[0]
            predicted_class = self.label_encoder.inverse_transform([predicted_class_idx])[0]

            # Map to numerical value
            trust_value = TRUST_TO_VALUE.get(predicted_class, DEFAULT_TRUST_VALUE)

            logger.debug(
                f"Text: {text[:30]}... | Source: {source} -> "
                f"Class: {predicted_class} -> Value: {trust_value}"
            )

            return trust_value

        except Exception as e:
            logger.error(f"Error during inference: {e}", exc_info=True)
            return DEFAULT_TRUST_VALUE

    def predict_with_confidence(self, text: Optional[str], source: Optional[str]) -> dict:
        """
        Predict trust with confidence scores from the classifier.

        Args:
            text: The news article text
            source: The news source/publisher

        Returns:
            Dictionary with:
            - 'value': Numerical trust value (0.0, 0.5, 1.0)
            - 'class': Predicted class name (HIGH, MEDIUM, LOW)
            - 'confidence': Confidence score for the predicted class
            - 'all_scores': Dict of all class scores

        Example:
            >>> result = classifier.predict_with_confidence("Tesla news", "Reuters")
            >>> print(result['class'], result['confidence'])
            # HIGH 0.94
        """
        # Handle edge cases
        preprocessed = self._preprocess_input(text, source)

        if preprocessed is None:
            logger.warning(
                f"Invalid input (text type: {type(text)}, source type: {type(source)}), "
                f"returning default"
            )
            return {
                "value": DEFAULT_TRUST_VALUE,
                "class": "MEDIUM",
                "confidence": 0.0,
                "all_scores": {},
            }

        try:
            # Generate embedding
            embedding = self.embedding_model.encode(
                preprocessed,
                convert_to_numpy=True,
            )

            # Get confidence scores
            confidence_scores = self.classifier.predict_proba([embedding])[0]

            # Predict class
            predicted_class_idx = np.argmax(confidence_scores)
            predicted_class = self.label_encoder.inverse_transform([predicted_class_idx])[0]
            confidence = confidence_scores[predicted_class_idx]

            # Map to numerical value
            trust_value = TRUST_TO_VALUE.get(predicted_class, DEFAULT_TRUST_VALUE)

            # Build score dictionary
            all_scores = {
                self.label_encoder.inverse_transform([i])[0]: float(score)
                for i, score in enumerate(confidence_scores)
            }

            return {
                "value": trust_value,
                "class": predicted_class,
                "confidence": float(confidence),
                "all_scores": all_scores,
            }

        except Exception as e:
            logger.error(f"Error during inference: {e}", exc_info=True)
            return {
                "value": DEFAULT_TRUST_VALUE,
                "class": "MEDIUM",
                "confidence": 0.0,
                "all_scores": {},
            }


# Convenience function for direct use (simple interface)
_global_classifier: Optional[TrustClassifier] = None


def initialize_trust_classifier(
    model_path: str = "models/trust_model_artifacts/trust_logistic_regression.joblib",
    encoder_path: str = "models/trust_model_artifacts/trust_label_encoder.joblib",
) -> None:
    """
    Initialize the global trust classifier instance.

    This allows you to initialize once and use the simple predict_trust() function
    without managing a classifier instance manually.

    Args:
        model_path: Path to the saved Logistic Regression model
        encoder_path: Path to the saved LabelEncoder
    """
    global _global_classifier
    _global_classifier = TrustClassifier(
        model_path=model_path,
        encoder_path=encoder_path,
    )


def predict_trust(text: Optional[str], source: Optional[str]) -> float:
    """
    Simple function to predict trust value for a text/source pair.

    Requires initialize_trust_classifier() to be called first.

    Args:
        text: News article text
        source: News source/publisher

    Returns:
        Numerical trust value (0.0, 0.5, or 1.0)

    Example:
        >>> initialize_trust_classifier()
        >>> value = predict_trust("Apple earnings", "Reuters")
        >>> print(value)  # 1.0 (HIGH trust)
    """
    if _global_classifier is None:
        raise RuntimeError(
            "Trust classifier not initialized. "
            "Call initialize_trust_classifier() first."
        )
    return _global_classifier.predict(text, source)


def predict_trust_with_confidence(text: Optional[str], source: Optional[str]) -> dict:
    """
    Simple function to predict trust with confidence scores.

    Requires initialize_trust_classifier() to be called first.

    Args:
        text: News article text
        source: News source/publisher

    Returns:
        Dictionary with prediction details (see TrustClassifier.predict_with_confidence)
    """
    if _global_classifier is None:
        raise RuntimeError(
            "Trust classifier not initialized. "
            "Call initialize_trust_classifier() first."
        )
    return _global_classifier.predict_trust_with_confidence(text, source)


if __name__ == "__main__":
    # Example usage
    print("Trust Model Inference Module")
    print("="*60)

    # Initialize the global classifier
    initialize_trust_classifier()

    # Test predictions with various source/text combinations
    test_cases = [
        ("Tesla Q1 2026 earnings results", "SEC Filing", "HIGH"),
        ("People familiar: Apple exploring new AI", "Bloomberg", "MEDIUM"),
        ("SHOCKING: Tesla stock to hit $1000!", "Reddit Post", "LOW"),
    ]

    for text, source, expected_trust in test_cases:
        value = predict_trust(text, source)
        print(f"\nText: {text}")
        print(f"Source: {source}")
        print(f"Trust Value: {value} (expected: {expected_trust})")

        result = predict_trust_with_confidence(text, source)
        print(f"Class: {result['class']}, Confidence: {result['confidence']:.3f}")
        print(f"All Scores: {result['all_scores']}")
