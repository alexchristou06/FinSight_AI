#!/usr/bin/env python3
"""
QUICK START: Trust Model Pipeline

This script provides a quick reference for the complete workflow.
See TRUST_MODEL_README.md for detailed documentation.
"""

import subprocess
import sys
from pathlib import Path


def print_section(title):
    """Print a formatted section header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def check_dependencies():
    """Check if required packages are installed."""
    print_section("STEP 0: Check Dependencies")

    try:
        import openai
        import pandas
        import sklearn
        import sentence_transformers
        import numpy
        import joblib

        print("✓ All dependencies installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("\nInstall with:")
        print("  pip install -r requirements-horizon.txt")
        return False


def step_1_generate_dataset():
    """Step 1: Generate synthetic dataset."""
    print_section("STEP 1: Generate Synthetic Dataset")

    print("""
This script generates ~1000 labeled financial news headlines using GPT.

Key feature: Includes source information (e.g., "Reuters", "Reddit Post")
to train the model on source credibility signals.

Required: OPENAI_API_KEY environment variable set

Script: generate_trust_synthetic_data.py
Output: trust_synthetic_data.csv (1000 rows)

Columns: text, source, ticker, label
Labels: HIGH, MEDIUM, LOW

Time: ~10-15 minutes
Cost: ~$1-2 in OpenAI API credits
""")

    if not Path("trust_synthetic_data.csv").exists():
        print("⚠ Dataset not found. To generate:")
        print("\n  export OPENAI_API_KEY='sk-...'")
        print("  python generate_trust_synthetic_data.py")
        return False
    else:
        print("✓ Dataset already exists at trust_synthetic_data.csv")
        return True


def step_2_train_model():
    """Step 2: Train the model."""
    print_section("STEP 2: Train Model")

    print("""
This script trains a Logistic Regression classifier on embeddings.

Key feature: Preprocesses by concatenating source + text before embedding.
This allows the model to learn source credibility signals.

Preprocessing example:
  "Source: Reuters | Text: Apple announces record earnings"

Input: trust_synthetic_data.csv
Output: models/trust_model_artifacts/
  - trust_logistic_regression.joblib
  - trust_label_encoder.joblib
  - embedding_model_name.txt
  - model_metadata.txt

Script: train_trust_model.py
Time: ~2-5 minutes
Data Split: 70% train, 15% val, 15% test
Expected Accuracy: ~89-91%
""")

    artifact_dir = Path("models/trust_model_artifacts")
    if not artifact_dir.exists():
        print("⚠ Model artifacts not found. To train:")
        print("\n  python train_trust_model.py")
        return False
    else:
        files = list(artifact_dir.glob("*.joblib")) + list(artifact_dir.glob("*.txt"))
        if len(files) >= 4:
            print(f"✓ Model artifacts found ({len(files)} files)")
            return True
        else:
            print("⚠ Model artifacts incomplete. Run:")
            print("\n  python train_trust_model.py")
            return False


def step_3_integrate_inference():
    """Step 3: Integrate inference."""
    print_section("STEP 3: Integrate Inference")

    print("""
Use the trained model in your pipeline.

Key difference from Horizon: Takes both TEXT and SOURCE as inputs.

Module: trust_inference.py

Two usage patterns:

Pattern A: Class Interface (Recommended for production)
---
  from trust_inference import TrustClassifier
  
  classifier = TrustClassifier(
      model_path="models/trust_model_artifacts/trust_logistic_regression.joblib",
      encoder_path="models/trust_model_artifacts/trust_label_encoder.joblib",
  )
  
  trust_value = classifier.predict(
      text="Apple announces record earnings",
      source="SEC Filing"
  )
  # Returns: 1.0 (HIGH), 0.5 (MEDIUM), or 0.0 (LOW)

Pattern B: Global Function Interface (Simple one-off use)
---
  from trust_inference import initialize_trust_classifier, predict_trust
  
  initialize_trust_classifier()
  value = predict_trust(
      text="Apple announces record earnings",
      source="SEC Filing"
  )

Output:
  1.0 = HIGH (official, tier-1 verified)
  0.5 = MEDIUM (credible but unverified)
  0.0 = LOW (speculative, unverified)
""")

    if Path("trust_inference.py").exists():
        print("✓ Inference module available at trust_inference.py")
        return True
    else:
        print("❌ trust_inference.py not found")
        return False


def step_4_test():
    """Step 4: Test the pipeline."""
    print_section("STEP 4: Test Pipeline")

    print("""
Run the integration tests to verify everything works.

Script: test_trust_pipeline.py

Tests:
  1. Synthetic data exists
  2. Model artifacts exist
  3. Inference works (with source/text pairs)
  4. Edge cases handled (None, empty, invalid types)
  5. Full integration example
""")

    if Path("test_trust_pipeline.py").exists():
        print("✓ Test script available at test_trust_pipeline.py")
        print("\nTo run tests:")
        print("  python test_trust_pipeline.py")
        return True
    else:
        print("❌ test_trust_pipeline.py not found")
        return False


def show_directory_structure():
    """Show the expected directory structure."""
    print_section("Directory Structure")

    print("""
Expected project layout after completing all steps:

FinSight_AI/
├── generate_trust_synthetic_data.py     # Step 1: Generate data
├── train_trust_model.py                 # Step 2: Train model
├── trust_inference.py                   # Step 3: Inference
├── test_trust_pipeline.py               # Step 4: Test
├── trust_synthetic_data.csv             # Generated data
├── TRUST_MODEL_README.md                # Full documentation
└── models/
    └── trust_model_artifacts/
        ├── trust_logistic_regression.joblib
        ├── trust_label_encoder.joblib
        ├── embedding_model_name.txt
        └── model_metadata.txt
""")


def show_quick_commands():
    """Show quick command reference."""
    print_section("Quick Command Reference")

    print("""
# Install dependencies (reuses horizon requirements)
pip install -r requirements-horizon.txt

# Step 1: Generate synthetic data (one-time, ~15 min)
export OPENAI_API_KEY='sk-...'
python generate_trust_synthetic_data.py

# Step 2: Train model (one-time, ~5 min)
python train_trust_model.py

# Step 3: Run tests
python test_trust_pipeline.py

# Step 4: Use in your code
python -c "
from trust_inference import TrustClassifier
clf = TrustClassifier(
    model_path='models/trust_model_artifacts/trust_logistic_regression.joblib',
    encoder_path='models/trust_model_artifacts/trust_label_encoder.joblib'
)
print(clf.predict('Apple earnings', 'SEC Filing'))  # 1.0 (HIGH)
print(clf.predict('Tesla rumors', 'Reddit Post'))   # 0.0 (LOW)
"
""")


def show_expected_outputs():
    """Show expected outputs at each step."""
    print_section("Expected Outputs")

    print("""
Step 1 - Generate Data:
  ✓ trust_synthetic_data.csv (CSV file with 1000 rows)
  Columns: text, source, ticker, label
  Example: "Apple announces earnings", "SEC Filing", "AAPL", "HIGH"
  
Step 2 - Train Model:
  ✓ Validation Accuracy: ~90%
  ✓ Test Accuracy: ~89%
  ✓ models/trust_model_artifacts/ (directory with 4 files)
  
Step 3 - Inference:
  ✓ predict("Apple earnings", "SEC Filing") → 1.0 (HIGH)
  ✓ predict("Apple rumors", "Bloomberg") → 0.5 (MEDIUM)
  ✓ predict("APPLE STOCK EXPLODE!!!", "Reddit Post") → 0.0 (LOW)
  
Step 4 - Integration:
  ✓ All tests pass
  ✓ Ready to use in pipeline
""")


def show_integration_example():
    """Show how to integrate with horizon model."""
    print_section("Integration with Horizon Model")

    print("""
Use both Trust and Horizon models together:

from horizon_inference import HorizonClassifier
from trust_inference import TrustClassifier

class FeatureExtractor:
    def __init__(self):
        self.horizon = HorizonClassifier(
            model_path="models/horizon_model_artifacts/horizon_logistic_regression.joblib",
            encoder_path="models/horizon_model_artifacts/horizon_label_encoder.joblib",
        )
        self.trust = TrustClassifier(
            model_path="models/trust_model_artifacts/trust_logistic_regression.joblib",
            encoder_path="models/trust_model_artifacts/trust_label_encoder.joblib",
        )
    
    def extract_features(self, article):
        return {
            'horizon': self.horizon.predict(article['text']),
            'trust': self.trust.predict(article['text'], article['source']),
        }

# Usage
extractor = FeatureExtractor()
for article in articles:
    features = extractor.extract_features(article)
    article.update(features)
    # article now has 'horizon' and 'trust' features
""")


def main():
    """Run the quick start guide."""
    print("\n" + "#"*70)
    print("#" + " "*68 + "#")
    print("#" + "  TRUST MODEL PIPELINE - QUICK START GUIDE".center(68) + "#")
    print("#" + " "*68 + "#")
    print("#"*70)

    print("""
This guide walks through the 4-step pipeline to implement the trust model.

For detailed documentation, see: TRUST_MODEL_README.md
For Horizon model, see: HORIZON_MODEL_README.md
""")

    # Show directory structure
    show_directory_structure()

    # Check dependencies
    print_section("Quick Command Reference")
    show_quick_commands()

    # Show expected outputs
    show_expected_outputs()

    # Show integration example
    show_integration_example()

    # Check current status
    print_section("Current Status")

    checks = [
        ("Dependencies", check_dependencies()),
        ("Step 1: Generate Dataset", step_1_generate_dataset()),
        ("Step 2: Train Model", step_2_train_model()),
        ("Step 3: Inference Module", step_3_integrate_inference()),
        ("Step 4: Test Script", step_4_test()),
    ]

    print("\nStatus:")
    for name, status in checks:
        icon = "✓" if status else "⚠"
        print(f"  {icon} {name}")

    # Full workflow
    print_section("Full Workflow")

    print("""
Complete end-to-end:

  1. Install:
     pip install -r requirements-horizon.txt

  2. Generate data (one-time, ~15 min):
     export OPENAI_API_KEY='sk-...'
     python generate_trust_synthetic_data.py

  3. Train model (one-time, ~5 min):
     python train_trust_model.py

  4. Test:
     python test_trust_pipeline.py

  5. Integrate into your pipeline:
     from trust_inference import TrustClassifier
     classifier = TrustClassifier(...)
     trust_value = classifier.predict(news_text, source)
""")

    # Next steps
    print_section("Next Steps")

    print("""
1. Review TRUST_MODEL_README.md for full documentation

2. Complete the pipeline:
   - Generate synthetic data
   - Train the model
   - Run tests

3. Integrate into your news pipeline:
   - Replace heuristic trust placeholder
   - Use TrustClassifier.predict(text, source)
   - Log confidence scores

4. Combine with Horizon model:
   - Both models together provide rich features
   - Horizon: impact time
   - Trust: source reliability

5. Monitor performance:
   - Track accuracy on real data
   - Collect user feedback
   - Plan for model retraining

6. Future improvements:
   - Collect real labeled examples
   - Fine-tune on your specific sources
   - Experiment with preprocessing (how source+text combine)
   - Try different classifiers
   - Ensemble multiple models
""")

    print("\n" + "#"*70 + "\n")


if __name__ == "__main__":
    main()
