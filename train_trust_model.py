"""
Trust Model Training Pipeline

This script trains a Logistic Regression classifier on top of MiniLM embeddings
to classify financial news articles into trust/reliability categories (HIGH, MEDIUM, LOW).

Key difference from Horizon: This model concatenates the source with the text before
embedding, because source is a critical signal for trust evaluation.

The pipeline:
1. Loads synthetic dataset from CSV
2. Preprocesses by concatenating source and text
3. Splits data into train (70%), validation (15%), test (15%)
4. Generates embeddings using sentence-transformers (all-MiniLM-L6-v2)
5. Trains a Logistic Regression classifier
6. Evaluates on validation and test sets
7. Saves the model and preprocessing objects to disk
"""

import os
import csv
import pickle
import joblib
import numpy as np
from typing import List, Tuple, Dict
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# Configuration
DATASET_PATH = "trust_synthetic_data.csv"
MODEL_OUTPUT_DIR = Path("models/trust_model_artifacts")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Small, fast, ~384 dims
RANDOM_STATE = 42


def load_dataset(filepath: str) -> pd.DataFrame:
    """Load the synthetic dataset from CSV."""
    print(f"Loading dataset from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} examples")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    return df


def preprocess_texts(
    texts: List[str],
    sources: List[str],
) -> List[str]:
    """
    Preprocess texts by concatenating source and text.
    
    Since trust heavily depends on source credibility, we include the source
    as part of the embedding input. This allows the model to learn the 
    relationship between source and trust.

    Args:
        texts: List of article texts
        sources: List of source names

    Returns:
        List of concatenated "Source: {source} | Text: {text}" strings
    """
    if len(texts) != len(sources):
        raise ValueError("texts and sources must have same length")

    preprocessed = [
        f"Source: {source} | Text: {text}"
        for source, text in zip(sources, texts)
    ]

    return preprocessed


def generate_embeddings(
    preprocessed_texts: List[str],
    model_name: str = EMBEDDING_MODEL,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Generate embeddings for preprocessed texts using SentenceTransformer.

    Args:
        preprocessed_texts: List of "Source: ... | Text: ..." strings
        model_name: Name of the sentence-transformers model
        batch_size: Batch size for embedding computation

    Returns:
        Array of shape (len(texts), embedding_dim)
    """
    print(f"\nLoading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"Generating embeddings for {len(preprocessed_texts)} preprocessed texts...")
    embeddings = model.encode(
        preprocessed_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    print(f"Embeddings shape: {embeddings.shape}")
    return embeddings


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train (70%), validation (15%), and test (15%) sets.

    Args:
        df: DataFrame with data
        test_size: Fraction for test set
        val_size: Fraction for validation set
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    # First split: separate out test set
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )

    # Second split: separate validation from train
    # Adjust val_size for the remaining data
    val_size_adjusted = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=train_val_df["label"],
    )

    print(f"\nData split:")
    print(f"  Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  Val:   {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"  Test:  {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")

    return train_df, val_df, test_df


def train_trust_model(
    dataset_path: str = DATASET_PATH,
    output_dir: Path = MODEL_OUTPUT_DIR,
) -> None:
    """
    Full training pipeline: load data, preprocess, embed, train, evaluate, save.

    Args:
        dataset_path: Path to synthetic dataset CSV
        output_dir: Directory to save model artifacts
    """
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    df = load_dataset(dataset_path)

    # Split into train/val/test
    train_df, val_df, test_df = split_dataset(df)

    # Preprocess texts (concatenate source and text)
    print("\n" + "="*60)
    print("PREPROCESSING PHASE")
    print("="*60)

    print("Preprocessing by concatenating source and text...")
    train_preprocessed = preprocess_texts(
        train_df["text"].tolist(),
        train_df["source"].tolist(),
    )
    val_preprocessed = preprocess_texts(
        val_df["text"].tolist(),
        val_df["source"].tolist(),
    )
    test_preprocessed = preprocess_texts(
        test_df["text"].tolist(),
        test_df["source"].tolist(),
    )

    print(f"Example preprocessed text (train):\n  {train_preprocessed[0]}")

    # Generate embeddings
    print("\n" + "="*60)
    print("EMBEDDING PHASE")
    print("="*60)

    train_embeddings = generate_embeddings(train_preprocessed)
    val_embeddings = generate_embeddings(val_preprocessed)
    test_embeddings = generate_embeddings(test_preprocessed)

    # Prepare labels and encode them
    print("\n" + "="*60)
    print("LABEL ENCODING")
    print("="*60)

    label_encoder = LabelEncoder()
    train_labels = label_encoder.fit_transform(train_df["label"].tolist())
    val_labels = label_encoder.transform(val_df["label"].tolist())
    test_labels = label_encoder.transform(test_df["label"].tolist())

    print(f"Classes: {label_encoder.classes_}")
    print(f"Encoded train labels: {np.unique(train_labels)}")

    # Train Logistic Regression
    print("\n" + "="*60)
    print("MODEL TRAINING")
    print("="*60)

    print("Training Logistic Regression classifier...")
    clf = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        multi_class="multinomial",
        solver="lbfgs",
        verbose=1,
    )
    clf.fit(train_embeddings, train_labels)
    print("Training complete!")

    # Evaluate on validation set
    print("\n" + "="*60)
    print("VALIDATION EVALUATION")
    print("="*60)

    val_preds = clf.predict(val_embeddings)
    val_accuracy = accuracy_score(val_labels, val_preds)
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print("\nValidation Classification Report:")
    print(classification_report(val_labels, val_preds, target_names=label_encoder.classes_))

    # Evaluate on test set
    print("\n" + "="*60)
    print("TEST EVALUATION")
    print("="*60)

    test_preds = clf.predict(test_embeddings)
    test_accuracy = accuracy_score(test_labels, test_preds)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print("\nTest Classification Report:")
    print(classification_report(test_labels, test_preds, target_names=label_encoder.classes_))

    # Save model and preprocessing objects
    print("\n" + "="*60)
    print("SAVING ARTIFACTS")
    print("="*60)

    model_path = output_dir / "trust_logistic_regression.joblib"
    encoder_path = output_dir / "trust_label_encoder.joblib"
    embedding_model_name_path = output_dir / "embedding_model_name.txt"
    metadata_path = output_dir / "model_metadata.txt"

    joblib.dump(clf, model_path)
    print(f"Saved model to {model_path}")

    joblib.dump(label_encoder, encoder_path)
    print(f"Saved label encoder to {encoder_path}")

    with open(embedding_model_name_path, "w") as f:
        f.write(EMBEDDING_MODEL)
    print(f"Saved embedding model name to {embedding_model_name_path}")

    # Save metadata
    metadata = {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": train_embeddings.shape[1],
        "num_classes": len(label_encoder.classes_),
        "classes": label_encoder.classes_.tolist(),
        "val_accuracy": float(val_accuracy),
        "test_accuracy": float(test_accuracy),
        "training_samples": len(train_df),
        "validation_samples": len(val_df),
        "test_samples": len(test_df),
        "preprocessing": "Concatenates source and text: 'Source: {source} | Text: {text}'",
    }

    with open(metadata_path, "w") as f:
        import json
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {metadata_path}")

    print(f"\nAll artifacts saved to {output_dir}")


if __name__ == "__main__":
    train_trust_model()
