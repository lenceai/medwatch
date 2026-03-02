#!/usr/bin/env python3
"""
Test script to verify MediWatch Pipeline v5.2.0 installation
Tests that all essential packages can be imported successfully.
"""

import sys
import importlib
from pathlib import Path

def test_package_import(package_name, display_name=None):
    """Test if a package can be imported."""
    if display_name is None:
        display_name = package_name
    
    try:
        # Handle packages with dashes in names
        import_name = package_name.replace('-', '_')
        module = importlib.import_module(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"✅ {display_name}: {version}")
        return True
    except ImportError as e:
        print(f"❌ {display_name}: Import failed - {e}")
        return False
    except Exception as e:
        print(f"⚠️  {display_name}: Warning - {e}")
        return True  # Package exists but version might be missing

def main():
    """Run installation verification tests."""
    print("🧪 MediWatch Pipeline v5.2.0 - Installation Verification")
    print("=" * 60)
    
    # Essential packages that must be available
    essential_packages = [
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('sklearn', 'Scikit-learn'),
        ('xgboost', 'XGBoost'),
        ('mlflow', 'MLflow'),
        ('zenml', 'ZenML'),
        ('yaml', 'PyYAML'),
        ('tqdm', 'TQDM'),
        ('joblib', 'Joblib'),
        ('kaggle', 'Kaggle')
    ]
    
    # Optional packages that enhance functionality
    optional_packages = [
        ('optuna', 'Optuna'),
        ('psutil', 'PSUtil'),
        ('seaborn', 'Seaborn'),
        ('requests', 'Requests'),
        ('numba', 'Numba'),
        ('memory_profiler', 'Memory Profiler'),
        ('aiofiles', 'AIOFiles')
    ]
    
    print("\n📦 Testing Essential Packages:")
    print("-" * 40)
    essential_success = 0
    for package, display_name in essential_packages:
        if test_package_import(package, display_name):
            essential_success += 1
    
    print(f"\nEssential packages: {essential_success}/{len(essential_packages)} ✅")
    
    print("\n🔧 Testing Optional Packages:")
    print("-" * 40)
    optional_success = 0
    for package, display_name in optional_packages:
        if test_package_import(package, display_name):
            optional_success += 1
    
    print(f"\nOptional packages: {optional_success}/{len(optional_packages)} ✅")
    
    print("\n📁 Testing Directory Structure:")
    print("-" * 40)
    required_dirs = [
        'output',
        'output/data',
        'output/features',
        'output/training',
        'output/inference',
        'output/logs'
    ]
    
    dir_success = 0
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"✅ {dir_path}")
            dir_success += 1
        else:
            print(f"❌ {dir_path}")
    
    print(f"\nDirectories: {dir_success}/{len(required_dirs)} ✅")
    
    print("\n🎯 Overall Installation Status:")
    print("=" * 60)
    
    if essential_success == len(essential_packages):
        print("🎉 SUCCESS: All essential packages are installed!")
        print("   You can run the pipeline with: python zen_main.py")
    else:
        print("⚠️  WARNING: Some essential packages are missing.")
        print("   Try running: bash install.sh --minimal")
        return 1
    
    if optional_success >= len(optional_packages) * 0.7:  # 70% of optional packages
        print("🚀 EXCELLENT: Most optional packages are available for enhanced functionality!")
    else:
        print("💡 INFO: Some optional packages are missing. Full functionality may be limited.")
        print("   For full features, run: bash install.sh")
    
    if dir_success == len(required_dirs):
        print("📁 GOOD: All required directories are present.")
    else:
        print("📁 INFO: Some directories are missing but will be created during pipeline execution.")
    
    print("\n✨ Installation verification completed!")
    return 0

if __name__ == "__main__":
    sys.exit(main()) 