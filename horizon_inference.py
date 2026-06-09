"""
Horizon Model Inference Module

This module provides the inference interface for the horizon classification model.
It loads a trained Logistic Regression model with MiniLM embeddings and provides
a simple function to classify financial news articles into horizon categories
(SHORT, MEDIUM, LONG) and map to numerical impact values.

This module is designed to replace the heuristic horizon placeholder in the
main feature extraction pipeline.

Usage:
    from horizon_inference import HorizonClassifier
    
    classifier = HorizonClassifier(
        model_path="models/horizon_model_artifacts/horizon_logistic_regression.joblib",
        encoder_path="models/horizon_model_artifacts/horizon_label_encoder.joblib",
    )
    
    horizon_value = classifier.predict("Your financial news text here")
    # Returns: 0.0 (SHORT), 0.5 (MEDIUM), or 1.0 (LONG)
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
HORIZON_TO_VALUE = {
    "SHORT": 0.0,
    "MEDIUM": 0.5,
    "LONG": 1.0,
}

# Default value for edge cases
DEFAULT_HORIZON_VALUE = 0.5  # MEDIUM is safe default


class HorizonClassifier:
    """
    Horizon classification model for financial news articles.

    This class encapsulates the inference pipeline:
    1. Load pre-trained MiniLM embedding model
    2. Load pre-trained Logistic Regression classifier
    3. Embed input text
    4. Predict horizon class
    5. Map to numerical value
    """

    def __init__(
        self,
        model_path: str,
        encoder_path: str,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
    ):
        """
        Initialize the horizon classifier.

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

        logger.info("Horizon classifier initialized successfully")
        logger.info(f"Classes: {self.label_encoder.classes_}")

    def predict(self, text: Optional[str]) -> float:
        """
        Predict the horizon impact value for a financial news article.

        Args:
            text: The news article text to classify. If None or empty, returns default.

        Returns:
            Numerical horizon value (0.0, 0.5, or 1.0) representing:
            - 0.0 (SHORT): Immediate to 1-2 trading days
            - 0.5 (MEDIUM): Days to weeks
            - 1.0 (LONG): Strategic/long-term effects

        Example:
            >>> classifier = HorizonClassifier(...)
            >>> value = classifier.predict("Apple announces record Q1 earnings")
            >>> print(value)  # 0.0 (SHORT impact)
        """
        # Handle edge cases
        if text is None or not isinstance(text, str):
            logger.warning(f"Invalid text input (type: {type(text)}), returning default")
            return DEFAULT_HORIZON_VALUE

        text = text.strip()
        if not text:
            logger.warning("Empty text, returning default value")
            return DEFAULT_HORIZON_VALUE

        try:
            # Generate embedding
            embedding = self.embedding_model.encode(
                text,
                convert_to_numpy=True,
            )

            # Predict class
            predicted_class_idx = self.classifier.predict([embedding])[0]
            predicted_class = self.label_encoder.inverse_transform([predicted_class_idx])[0]

            # Map to numerical value
            horizon_value = HORIZON_TO_VALUE.get(predicted_class, DEFAULT_HORIZON_VALUE)

            logger.debug(f"Text: {text[:50]}... -> Class: {predicted_class} -> Value: {horizon_value}")

            return horizon_value

        except Exception as e:
            logger.error(f"Error during inference: {e}", exc_info=True)
            return DEFAULT_HORIZON_VALUE

    def predict_with_confidence(self, text: Optional[str]) -> dict:
        """
        Predict horizon with confidence scores from the classifier.

        Args:
            text: The news article text to classify

        Returns:
            Dictionary with:
            - 'value': Numerical horizon value (0.0, 0.5, 1.0)
            - 'class': Predicted class name (SHORT, MEDIUM, LONG)
            - 'confidence': Confidence score for the predicted class
            - 'all_scores': Dict of all class scores

        Example:
            >>> result = classifier.predict_with_confidence("Apple earnings...")
            >>> print(result['class'], result['confidence'])
            # SHORT 0.92
        """
        # Handle edge cases
        if text is None or not isinstance(text, str):
            logger.warning("Invalid text input, returning default")
            return {
                "value": DEFAULT_HORIZON_VALUE,
                "class": "MEDIUM",
                "confidence": 0.0,
                "all_scores": {},
            }

        text = text.strip()
        if not text:
            logger.warning("Empty text, returning default value")
            return {
                "value": DEFAULT_HORIZON_VALUE,
                "class": "MEDIUM",
                "confidence": 0.0,
                "all_scores": {},
            }

        try:
            # Generate embedding
            embedding = self.embedding_model.encode(
                text,
                convert_to_numpy=True,
            )

            # Get confidence scores
            confidence_scores = self.classifier.predict_proba([embedding])[0]

            # Predict class
            predicted_class_idx = np.argmax(confidence_scores)
            predicted_class = self.label_encoder.inverse_transform([predicted_class_idx])[0]
            confidence = confidence_scores[predicted_class_idx]

            # Map to numerical value
            horizon_value = HORIZON_TO_VALUE.get(predicted_class, DEFAULT_HORIZON_VALUE)

            # Build score dictionary
            all_scores = {
                self.label_encoder.inverse_transform([i])[0]: float(score)
                for i, score in enumerate(confidence_scores)
            }

            return {
                "value": horizon_value,
                "class": predicted_class,
                "confidence": float(confidence),
                "all_scores": all_scores,
            }

        except Exception as e:
            logger.error(f"Error during inference: {e}", exc_info=True)
            return {
                "value": DEFAULT_HORIZON_VALUE,
                "class": "MEDIUM",
                "confidence": 0.0,
                "all_scores": {},
            }


# Convenience function for direct use (simple interface)
_global_classifier: Optional[HorizonClassifier] = None


def initialize_horizon_classifier(
    model_path: str = "models/horizon_model_artifacts/horizon_logistic_regression.joblib",
    encoder_path: str = "models/horizon_model_artifacts/horizon_label_encoder.joblib",
) -> None:
    """
    Initialize the global horizon classifier instance.

    This allows you to initialize once and use the simple predict_horizon() function
    without managing a classifier instance manually.

    Args:
        model_path: Path to the saved Logistic Regression model
        encoder_path: Path to the saved LabelEncoder
    """
    global _global_classifier
    _global_classifier = HorizonClassifier(
        model_path=model_path,
        encoder_path=encoder_path,
    )


def predict_horizon(text: Optional[str]) -> float:
    """
    Simple function to predict horizon value for a text.

    Requires initialize_horizon_classifier() to be called first.

    Args:
        text: News article text

    Returns:
        Numerical horizon value (0.0, 0.5, or 1.0)

    Example:
        >>> initialize_horizon_classifier()
        >>> value = predict_horizon("Tesla announces new factory")
        >>> print(value)  # 1.0 (LONG impact)
    """
    if _global_classifier is None:
        raise RuntimeError(
            "Horizon classifier not initialized. "
            "Call initialize_horizon_classifier() first."
        )
    return _global_classifier.predict(text)


def predict_horizon_with_confidence(text: Optional[str]) -> dict:
    """
    Simple function to predict horizon with confidence scores.

    Requires initialize_horizon_classifier() to be called first.

    Args:
        text: News article text

    Returns:
        Dictionary with prediction details (see HorizonClassifier.predict_with_confidence)
    """
    if _global_classifier is None:
        raise RuntimeError(
            "Horizon classifier not initialized. "
            "Call initialize_horizon_classifier() first."
        )
    return _global_classifier.predict_with_confidence(text)


if __name__ == "__main__":
    # Example usage
    print("Horizon Model Inference Module")
    print("="*60)

    # Initialize the global classifier
    initialize_horizon_classifier()

    # Test predictions
    test_cases = [
        "Tesla Reports Record Q1 2026 Earnings Beat",
        "Microsoft Announces 10-Year AI Development Roadmap",
        "Apple Expands Production in Taiwan; New Facility Planned",
    ]

    for text in test_cases:
        value = predict_horizon(text)
        print(f"\nText: {text}")
        print(f"Horizon Value: {value}")

        result = predict_horizon_with_confidence(text)
        print(f"Class: {result['class']}, Confidence: {result['confidence']:.3f}")
        print(f"All Scores: {result['all_scores']}")
