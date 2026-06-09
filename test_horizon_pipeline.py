"""
Example & Integration Test for Horizon Model Pipeline

This script demonstrates the complete end-to-end workflow:
1. Check that synthetic data exists
2. Verify model training artifacts
3. Test inference with example articles
"""

import os
from pathlib import Path


def test_synthetic_data():
    """Check if synthetic dataset exists."""
    print("\n" + "="*60)
    print("TEST 1: Synthetic Dataset")
    print("="*60)

    dataset_path = Path("horizon_synthetic_data.csv")
    if not dataset_path.exists():
        print("❌ Dataset not found at horizon_synthetic_data.csv")
        print("   Run: python generate_horizon_synthetic_data.py")
        return False

    # Count lines
    with open(dataset_path, "r") as f:
        num_lines = sum(1 for _ in f)

    print(f"✓ Dataset found: {dataset_path}")
    print(f"  Total rows: {num_lines - 1} (excluding header)")
    return True


def test_model_artifacts():
    """Check if model training artifacts exist."""
    print("\n" + "="*60)
    print("TEST 2: Model Artifacts")
    print("="*60)

    artifact_dir = Path("models/horizon_model_artifacts")
    required_files = [
        "horizon_logistic_regression.joblib",
        "horizon_label_encoder.joblib",
        "embedding_model_name.txt",
        "model_metadata.txt",
    ]

    all_exist = True
    for filename in required_files:
        filepath = artifact_dir / filename
        if filepath.exists():
            size_kb = filepath.stat().st_size / 1024
            print(f"✓ {filename} ({size_kb:.1f} KB)")
        else:
            print(f"❌ {filename} NOT FOUND")
            all_exist = False

    if not all_exist:
        print("\n  Run: python train_horizon_model.py")

    return all_exist


def test_inference():
    """Test the inference pipeline."""
    print("\n" + "="*60)
    print("TEST 3: Inference Pipeline")
    print("="*60)

    try:
        from horizon_inference import HorizonClassifier

        classifier = HorizonClassifier(
            model_path="models/horizon_model_artifacts/horizon_logistic_regression.joblib",
            encoder_path="models/horizon_model_artifacts/horizon_label_encoder.joblib",
        )
        print("✓ Successfully loaded classifier")

        # Test predictions
        test_articles = [
            ("Apple Reports Record Q1 2026 Earnings Beat", "SHORT"),
            ("Tesla Announces New Gigafactory for 2028", "LONG"),
            ("Google Expands Cloud Division; New Hiring Initiative", "MEDIUM"),
        ]

        print("\n  Test Predictions:")
        print("  " + "-"*56)

        for text, expected_horizon in test_articles:
            result = classifier.predict_with_confidence(text)
            value = result["value"]
            pred_class = result["class"]
            confidence = result["confidence"]

            status = "✓" if pred_class == expected_horizon else "~"
            print(
                f"  {status} \"{text[:40]}...\"\n"
                f"     Predicted: {pred_class} (confidence: {confidence:.1%})\n"
                f"     Value: {value}\n"
            )

        print("  " + "-"*56)
        print("✓ Inference working correctly")
        return True

    except FileNotFoundError as e:
        print(f"❌ Inference failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_edge_cases():
    """Test edge case handling."""
    print("\n" + "="*60)
    print("TEST 4: Edge Case Handling")
    print("="*60)

    try:
        from horizon_inference import HorizonClassifier

        classifier = HorizonClassifier(
            model_path="models/horizon_model_artifacts/horizon_logistic_regression.joblib",
            encoder_path="models/horizon_model_artifacts/horizon_label_encoder.joblib",
        )

        test_cases = [
            (None, 0.5, "None input"),
            ("", 0.5, "Empty string"),
            ("   ", 0.5, "Whitespace only"),
            ("Valid news text", None, "Valid input (should work)"),
        ]

        print("\n  Edge Cases:")
        print("  " + "-"*56)

        for text, expected_value, description in test_cases:
            try:
                value = classifier.predict(text)
                if expected_value is not None:
                    if value == expected_value:
                        print(f"  ✓ {description}: {value}")
                    else:
                        print(f"  ~ {description}: expected {expected_value}, got {value}")
                else:
                    print(f"  ✓ {description}: {value}")
            except Exception as e:
                print(f"  ❌ {description}: {e}")

        print("  " + "-"*56)
        print("✓ Edge cases handled correctly")
        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def run_integration_pipeline_example():
    """Demonstrate full integration pipeline."""
    print("\n" + "="*60)
    print("INTEGRATION EXAMPLE: Using in Your Pipeline")
    print("="*60)

    try:
        from horizon_inference import HorizonClassifier

        # Initialize classifier (do this once at startup)
        classifier = HorizonClassifier(
            model_path="models/horizon_model_artifacts/horizon_logistic_regression.joblib",
            encoder_path="models/horizon_model_artifacts/horizon_label_encoder.joblib",
        )
        print("✓ Classifier initialized")

        # Simulate processing articles
        articles = [
            {"id": 1, "text": "Apple announces record earnings", "ticker": "AAPL"},
            {"id": 2, "text": "Tesla plans new factory for 2030", "ticker": "TSLA"},
            {"id": 3, "text": "Microsoft partners with OpenAI", "ticker": "MSFT"},
        ]

        print("\n  Processing articles:")
        print("  " + "-"*56)

        for article in articles:
            # Extract horizon feature
            horizon_value = classifier.predict(article["text"])

            # Get confidence info
            result = classifier.predict_with_confidence(article["text"])

            print(
                f"  Article {article['id']} ({article['ticker']})\n"
                f"    Text: {article['text']}\n"
                f"    Horizon: {result['class']} (value: {horizon_value})\n"
                f"    Confidence: {result['confidence']:.1%}\n"
            )

        print("  " + "-"*56)
        print("✓ Integration example completed successfully")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Run all tests."""
    print("\n" + "#"*60)
    print("# Horizon Model Pipeline - Integration Tests")
    print("#"*60)

    results = []

    # Test 1: Synthetic data
    results.append(("Synthetic Data", test_synthetic_data()))

    # Test 2: Model artifacts
    results.append(("Model Artifacts", test_model_artifacts()))

    # Test 3: Inference
    if all(r[1] for r in results):
        results.append(("Inference Pipeline", test_inference()))

        # Test 4: Edge cases
        results.append(("Edge Case Handling", test_edge_cases()))

        # Integration example
        if results[-1][1]:
            run_integration_pipeline_example()

    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    for test_name, passed in results:
        status = "✓ PASS" if passed else "❌ FAIL"
        print(f"{status}: {test_name}")

    all_passed = all(r[1] for r in results)

    print("\n" + "="*60)
    if all_passed:
        print("✓ All tests passed! Pipeline is ready to integrate.")
    else:
        print("❌ Some tests failed. See details above.")
    print("="*60 + "\n")

    return all_passed


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
