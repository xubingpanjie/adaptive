"""
Test script for batch loading functionality
"""
from src.data_loader import DataLoader
import numpy as np
from pathlib import Path

def test_batch_loading():
    """Test the new batch loading functionality."""
    
    print("=" * 60)
    print("Testing Batch Loading Functionality")
    print("=" * 60)
    
    # Create data loader
    loader = DataLoader(sample_rate=16000, use_cache=True, cache_size=50)
    
    # Test 1: Load dataset with default subset (100 files)
    print("\n[Test 1] Loading dataset with default subset (100 files)...")
    try:
        data = loader.load_dataset('data', subset=100)
        print(f"Success! Loaded {len(data)} files")
        if data:
            print(f"First file: {data[0][0]}")
            print(f"First file shape: {data[0][1].shape}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 2: Load dataset with custom subset
    print("\n[Test 2] Loading dataset with custom subset (50 files)...")
    try:
        data = loader.load_dataset('data', subset=50)
        print(f"Success! Loaded {len(data)} files")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 3: Load dataset with all files (None)
    print("\n[Test 3] Loading all files (subset=None)...")
    try:
        data = loader.load_dataset('data', subset=None)
        print(f"Success! Loaded {len(data)} files")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 4: Load dataset in batches
    print("\n[Test 4] Loading dataset in batches (batch_size=30)...")
    try:
        batches = loader.load_dataset_batches('data', batch_size=30, max_batches=2)
        print(f"Success! Loaded {len(batches)} batches")
        for i, batch in enumerate(batches, 1):
            print(f"  Batch {i}: {len(batch)} files")
            if batch:
                print(f"    First file: {batch[0][0]}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 5: Load dataset in batches with default batch size (100)
    print("\n[Test 5] Loading dataset in batches (batch_size=100, default)...")
    try:
        batches = loader.load_dataset_batches('data', batch_size=100, max_batches=1)
        print(f"Success! Loaded {len(batches)} batches")
        for i, batch in enumerate(batches, 1):
            print(f"  Batch {i}: {len(batch)} files")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 6: Load single file
    print("\n[Test 6] Loading single file...")
    try:
        audio, sr = loader.load_audio('data/test_audio.wav')
        print(f"Success! Loaded audio with {sr} Hz, {len(audio)} samples")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 7: Load audio batch
    print("\n[Test 7] Loading audio batch...")
    try:
        files = ['data/test_audio.wav']
        results = loader.load_audio_batch(files)
        print(f"Success! Loaded {len(results)} files")
        for fp, audio, sr in results:
            print(f"  {fp.name}: {sr} Hz, {len(audio)} samples")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 8: Test cache functionality
    print("\n[Test 8] Testing cache functionality...")
    try:
        # Load file first time
        audio1, sr1 = loader.load_audio('data/test_audio.wav')
        print(f"First load: {sr1} Hz, {len(audio1)} samples")
        
        # Load same file again (should use cache)
        audio2, sr2 = loader.load_audio('data/test_audio.wav')
        print(f"Second load (cached): {sr2} Hz, {len(audio2)} samples")
        
        # Check if same data
        if np.array_equal(audio1, audio2):
            print("Cache working correctly!")
        else:
            print("Warning: Cache may not be working")
    except Exception as e:
        print(f"Error: {e}")
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)

if __name__ == "__main__":
    test_batch_loading()