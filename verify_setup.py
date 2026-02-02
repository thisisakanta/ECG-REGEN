"""
Environment verification script for ECG-ReGen
Run this to check if all dependencies are properly installed
"""

import sys

def check_environment():
    """Verify all required packages are installed and working"""
    
    print("=" * 80)
    print("ECG-ReGen Environment Verification")
    print("=" * 80)
    
    all_ok = True
    
    # Check Python version
    print(f"\n✓ Python: {sys.version}")
    if sys.version_info < (3, 8):
        print("  ⚠ Warning: Python 3.8+ recommended")
        all_ok = False
    
    # Check PyTorch
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
        print(f"  - CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  - CUDA version: {torch.version.cuda}")
            print(f"  - GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
                # Get GPU memory
                props = torch.cuda.get_device_properties(i)
                print(f"    Memory: {props.total_memory / 1024**3:.1f} GB")
        else:
            print("  ⚠ Warning: CUDA not available, will use CPU (slower)")
    except ImportError as e:
        print(f"✗ PyTorch: Not installed - {e}")
        all_ok = False
    
    # Check Transformers
    try:
        import transformers
        print(f"✓ Transformers: {transformers.__version__}")
    except ImportError as e:
        print(f"✗ Transformers: Not installed - {e}")
        all_ok = False
    
    # Check FAISS
    try:
        import faiss
        print(f"✓ FAISS: Version available")
        # Test FAISS functionality
        import numpy as np
        test_data = np.random.random((10, 128)).astype('float32')
        index = faiss.IndexFlatL2(128)
        index.add(test_data)
        print(f"  - FAISS functional test: Passed")
    except ImportError as e:
        print(f"✗ FAISS: Not installed - {e}")
        all_ok = False
    except Exception as e:
        print(f"✗ FAISS: Installed but not working - {e}")
        all_ok = False
    
    # Check other packages
    packages = {
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'scipy': 'SciPy',
        'sklearn': 'Scikit-learn',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'wfdb': 'WFDB',
        'rouge_score': 'ROUGE Score',
        'bert_score': 'BERTScore',
        'tqdm': 'tqdm',
        'yaml': 'PyYAML',
        'tensorboard': 'TensorBoard'
    }
    
    print("\nChecking other dependencies:")
    for module, name in packages.items():
        try:
            mod = __import__(module)
            version = getattr(mod, '__version__', 'unknown')
            print(f"  ✓ {name}: {version}")
        except ImportError:
            print(f"  ✗ {name}: Not installed")
            all_ok = False
    
    # Test model imports
    print("\nChecking ECG-ReGen modules:")
    try:
        from config import Config
        print(f"  ✓ config.py: Loaded")
        print(f"    - Batch size: {Config.BATCH_SIZE}")
        print(f"    - Embedding dim: {Config.EMBEDDING_DIM}")
        print(f"    - k (reports): {Config.K_REPORT_GENERATION}")
    except Exception as e:
        print(f"  ✗ config.py: {e}")
        all_ok = False
    
    try:
        from models.ecg_encoder import ECGEncoder
        print(f"  ✓ models.ecg_encoder: Loaded")
    except Exception as e:
        print(f"  ✗ models.ecg_encoder: {e}")
        all_ok = False
    
    try:
        from models.text_encoder import TextEncoder
        print(f"  ✓ models.text_encoder: Loaded")
    except Exception as e:
        print(f"  ✗ models.text_encoder: {e}")
        all_ok = False
    
    try:
        from retrieval.faiss_retriever import FAISSRetriever
        print(f"  ✓ retrieval.faiss_retriever: Loaded")
    except Exception as e:
        print(f"  ✗ retrieval.faiss_retriever: {e}")
        all_ok = False
    
    # Summary
    print("\n" + "=" * 80)
    if all_ok:
        print("✓ All checks passed! Environment is ready.")
        print("\nNext steps:")
        print("  1. Download PTB-XL dataset (see QUICKSTART.md)")
        print("  2. Run: python example.py")
        print("  3. Train: python train.py --data_dir ./data/ptb-xl")
    else:
        print("✗ Some checks failed. Please install missing packages.")
        print("\nTo fix:")
        print("  conda env create -f environment.yml")
        print("  conda activate ecg_regen")
    print("=" * 80)
    
    return all_ok

if __name__ == "__main__":
    success = check_environment()
    sys.exit(0 if success else 1)
