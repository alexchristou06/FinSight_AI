"""Quick verification that the new backbone system works."""

print("Testing news_pipeline backward compatibility and factory...")
print()

# NOTE: This script has broken imports and is quarantined.
# The new_news_pipeline module has replaced the old news_pipeline.
# For verification, use the new_news_pipeline.playground instead.

print("❌ This script is quarantined due to broken imports.")
print("   Use 'python -m new_news_pipeline.playground' instead.")
exit(1)

# # Test 1: Old API still works
# print("1. Testing backward compatibility (old API)...")
# from news_pipeline import LMBackbone, NewsEncoder, NewsItem
# from datetime import datetime
#
# lm = LMBackbone(d_model=384)
# encoder = NewsEncoder(lm_backbone=lm, m_hidden=32)
# news = [NewsItem("AAPL", datetime(2025, 11, 23, 10, 0), "Test", "Reuters", "headline")]
# z_t = encoder.encode_window(news, datetime(2025, 11, 23, 18, 0))
# print(f"   ✓ Old API works: output shape = {z_t.shape}")
#
# # Test 2: Factory with dummy hash
# print("\n2. Testing factory with 'dummy_hash'...")
# from news_pipeline import make_lm_backbone

lm_hash = make_lm_backbone(kind="dummy_hash", d_model=256)
vec = lm_hash.encode("Test text")
print(f"   ✓ Factory dummy_hash works: shape = {vec.shape}")

# Test 3: Factory with dummy bow
print("\n3. Testing factory with 'dummy_bow'...")
lm_bow = make_lm_backbone(kind="dummy_bow", d_model=128, vocab_size=5000)
vec = lm_bow.encode("Test text")
print(f"   ✓ Factory dummy_bow works: shape = {vec.shape}")

# Test 4: Check HF availability
print("\n4. Checking HuggingFace backend availability...")
try:
    from news_pipeline import HuggingFaceLMBackbone
    if HuggingFaceLMBackbone is not None:
        print("   ⚠️ HuggingFaceLMBackbone imported but torch not available")
    else:
        print("   ℹ️ HuggingFaceLMBackbone = None (torch/transformers not installed)")
except ImportError:
    print("   ℹ️ HuggingFaceLMBackbone not available (expected without torch)")

# Test 5: Factory error handling
print("\n5. Testing factory error handling...")
try:
    make_lm_backbone(kind="invalid")
    print("   ✗ Should have raised ValueError")
except ValueError as e:
    print(f"   ✓ Correctly raised ValueError: {e}")

print("\n" + "="*60)
print("✅ All backward compatibility and factory tests passed!")
print("="*60)
print("\nThe package can be used without torch/transformers.")
print("To use HuggingFace models, install: pip install torch transformers")
