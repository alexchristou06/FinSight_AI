#!/usr/bin/env python3
"""
QUICK START: Horizon Model Pipeline

This script provides a quick reference for the complete workflow.
See HORIZON_MODEL_README.md for detailed documentation.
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

Required: OPENAI_API_KEY environment variable set

Script: generate_horizon_synthetic_data.py
Output: horizon_synthetic_data.csv (1000 rows)

Time: ~10-15 minutes
Cost: ~$1-2 in OpenAI API credits
""")

    if not Path("horizon_synthetic_data.csv").exists():
        print("⚠ Dataset not found. To generate:")
        print("\n  export OPENAI_API_KEY='sk-...'")
        print("  python generate_horizon_synthetic_data.py")
        return False
    else:
        print("✓ Dataset already exists at horizon_synthetic_data.csv")
        return True


def step_2_train_model():
    """Step 2: Train the model."""
    print_section("STEP 2: Train Model")

    print("""
This script trains a Logistic Regression classifier on embeddings.

Input: horizon_synthetic_data.csv
Output: models/horizon_model_artifacts/
  - horizon_logistic_regression.joblib
  - horizon_label_encoder.joblib
  - embedding_model_name.txt
  - model_metadata.txt

Script: train_horizon_model.py
Time: ~2-5 minutes (depending on CPU/GPU)
""")

    artifact_dir = Path("models/horizon_model_artifacts")
    if not artifact_dir.exists():
        print("⚠ Model artifacts not found. To train:")
        print("\n  python train_horizon_model.py")
        return False
    else:
        files = list(artifact_dir.glob("*.joblib")) + list(artifact_dir.glob("*.txt"))
        if len(files) >= 4:
            print(f"✓ Model artifacts found ({len(files)} files)")
            return True
        else:
            print("⚠ Model artifacts incomplete. Run:")
            print("\n  python train_horizon_model.py")
            return False


def step_3_integrate_inference():
    """Step 3: Integrate inference."""
    print_section("STEP 3: Integrate Inference")

    print("""
Use the trained model in your pipeline.

Module: horizon_inference.py

Two usage patterns:

Pattern A: Class Interface (Recommended for production)
---
  from horizon_inference import HorizonClassifier
  
  classifier = HorizonClassifier(
      model_path="models/horizon_model_artifacts/horizon_logistic_regression.joblib",
      encoder_path="models/horizon_model_artifacts/horizon_label_encoder.joblib",
  )
  
  horizon_value = classifier.predict("Your news text here")
  # Returns: 0.0 (SHORT), 0.5 (MEDIUM), or 1.0 (LONG)

Pattern B: Global Function Interface (Simple one-off use)
---
  from horizon_inference import initialize_horizon_classifier, predict_horizon
  
  initialize_horizon_classifier()
  value = predict_horizon("Your news text here")

Output: 
  0.0 = SHORT (immediate, 1-2 days)
  0.5 = MEDIUM (days to weeks)
  1.0 = LONG (strategic, long-term)
""")

    if Path("horizon_inference.py").exists():
        print("✓ Inference module available at horizon_inference.py")
        return True
    else:
        print("❌ horizon_inference.py not found")
        return False


def step_4_test():
    """Step 4: Test the pipeline."""
    print_section("STEP 4: Test Pipeline")

    print("""
Run the integration tests to verify everything works.

Script: test_horizon_pipeline.py

Tests:
  1. Synthetic data exists
  2. Model artifacts exist
  3. Inference works
  4. Edge cases handled
  5. Full integration example
""")

    if Path("test_horizon_pipeline.py").exists():
        print("✓ Test script available at test_horizon_pipeline.py")
        print("\nTo run tests:")
        print("  python test_horizon_pipeline.py")
        return True
    else:
        print("❌ test_horizon_pipeline.py not found")
        return False


def show_directory_structure():
    """Show the expected directory structure."""
    print_section("Directory Structure")

    print("""
Expected project layout after completing all steps:

FinSight_AI/
├── generate_horizon_synthetic_data.py  # Step 1: Generate data
├── train_horizon_model.py              # Step 2: Train model
├── horizon_inference.py                # Step 3: Inference
├── test_horizon_pipeline.py            # Step 4: Test
├── horizon_synthetic_data.csv          # Generated data
├── requirements-horizon.txt
├── HORIZON_MODEL_README.md             # Full documentation
└── models/
    └── horizon_model_artifacts/
        ├── horizon_logistic_regression.joblib
        ├── horizon_label_encoder.joblib
        ├── embedding_model_name.txt
        └── model_metadata.txt
""")


def show_quick_commands():
    """Show quick command reference."""
    print_section("Quick Command Reference")

    print("""
# Install dependencies
pip install -r requirements-horizon.txt

# Step 1: Generate synthetic data (one-time, ~15 min)
export OPENAI_API_KEY='sk-...'
python generate_horizon_synthetic_data.py

# Step 2: Train model (one-time, ~5 min)
python train_horizon_model.py

# Step 3: Run tests
python test_horizon_pipeline.py

# Step 4: Use in your code
python -c "
from horizon_inference import HorizonClassifier
clf = HorizonClassifier(
    model_path='models/horizon_model_artifacts/horizon_logistic_regression.joblib',
    encoder_path='models/horizon_model_artifacts/horizon_label_encoder.joblib'
)
print(clf.predict('Apple announces record earnings'))  # 0.0 (SHORT)
"
""")


def show_expected_outputs():
    """Show expected outputs at each step."""
    print_section("Expected Outputs")

    print("""
Step 1 - Generate Data:
  ✓ horizon_synthetic_data.csv (CSV file with 1000 rows)
  Columns: text, source, ticker, label
  
Step 2 - Train Model:
  ✓ Validation Accuracy: ~87%
  ✓ Test Accuracy: ~86%
  ✓ models/horizon_model_artifacts/ (directory with 4 files)
  
Step 3 - Inference:
  ✓ predict("Apple earnings") → 0.0 (SHORT)
  ✓ predict("Tesla 2030 plans") → 1.0 (LONG)
  ✓ predict("Google partnerships") → 0.5 (MEDIUM)
  
Step 4 - Integration:
  ✓ All tests pass
  ✓ Ready to use in pipeline
""")


def main():
    """Run the quick start guide."""
    print("\n" + "#"*70)
    print("#" + " "*68 + "#")
    print("#" + "  HORIZON MODEL PIPELINE - QUICK START GUIDE".center(68) + "#")
    print("#" + " "*68 + "#")
    print("#"*70)

    print("""
This guide walks through the 4-step pipeline to implement the horizon model.

For detailed documentation, see: HORIZON_MODEL_README.md
""")

    # Show directory structure
    show_directory_structure()

    # Check dependencies
    print_section("Quick Command Reference")
    show_quick_commands()

    # Show expected outputs
    show_expected_outputs()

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
     python generate_horizon_synthetic_data.py

  3. Train model (one-time, ~5 min):
     python train_horizon_model.py

  4. Test:
     python test_horizon_pipeline.py

  5. Integrate into your pipeline:
     from horizon_inference import HorizonClassifier
     classifier = HorizonClassifier(...)
     horizon_value = classifier.predict(news_text)
""")

    # Next steps
    print_section("Next Steps")

    print("""
1. Review HORIZON_MODEL_README.md for full documentation

2. Complete the pipeline:
   - Generate synthetic data
   - Train the model
   - Run tests

3. Integrate into your news pipeline:
   - Replace heuristic horizon placeholder
   - Use HorizonClassifier.predict()
   - Log confidence scores

4. Monitor performance:
   - Track accuracy on real data
   - Collect user feedback
   - Plan for model retraining

5. Future improvements:
   - Collect real labeled examples
   - Fine-tune embedding model
   - Try different classifiers
   - Ensemble multiple models
""")

    print("\n" + "#"*70 + "\n")


if __name__ == "__main__":
    main()
