"""
Pytest configuration and shared fixtures for MediWatch testing.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
import logging
import os
from typing import Dict, Any, Generator

# Import project modules
from cache_manager import SmartCacheManager, CacheConfig
from config_manager import ConfigManager, PipelineConfig
from utils import setup_logger


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Set up test environment variables and logging."""
    os.environ["ENVIRONMENT"] = "testing"
    os.environ["PYTHONPATH"] = str(Path(__file__).parent.parent)
    os.environ["NUMBA_CACHE_DIR"] = str(Path("output") / "test_cache")
    
    # Configure logging for tests
    logging.getLogger().setLevel(logging.WARNING)
    
    yield
    
    # Cleanup
    if "NUMBA_CACHE_DIR" in os.environ:
        cache_dir = Path(os.environ["NUMBA_CACHE_DIR"])
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)


@pytest.fixture
def temp_directory() -> Generator[Path, None, None]:
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def sample_diabetic_data() -> pd.DataFrame:
    """Create sample diabetic readmission data for testing."""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'race': np.random.choice(['Caucasian', 'AfricanAmerican', 'Hispanic', 'Asian', 'Other'], n_samples),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'age': np.random.choice(['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)', 
                               '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)'], n_samples),
        'admission_type_id': np.random.randint(1, 9, n_samples),
        'discharge_disposition_id': np.random.randint(1, 30, n_samples),
        'admission_source_id': np.random.randint(1, 26, n_samples),
        'time_in_hospital': np.random.randint(1, 15, n_samples),
        'num_lab_procedures': np.random.randint(0, 100, n_samples),
        'num_procedures': np.random.randint(0, 10, n_samples),
        'num_medications': np.random.randint(1, 50, n_samples),
        'number_outpatient': np.random.randint(0, 20, n_samples),
        'number_emergency': np.random.randint(0, 10, n_samples),
        'number_inpatient': np.random.randint(0, 5, n_samples),
        'diag_1': np.random.choice(['250.01', '250.02', '401.9', '428.0', '599.0'], n_samples),
        'diag_2': np.random.choice(['250.01', '250.02', '401.9', '428.0', '599.0', ''], n_samples),
        'diag_3': np.random.choice(['250.01', '250.02', '401.9', '428.0', '599.0', ''], n_samples),
        'number_diagnoses': np.random.randint(1, 16, n_samples),
        'max_glu_serum': np.random.choice(['None', 'Norm', '>200', '>300'], n_samples),
        'A1Cresult': np.random.choice(['None', 'Norm', '>7', '>8'], n_samples),
        'metformin': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'insulin': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'change': np.random.choice(['No', 'Ch'], n_samples),
        'diabetesMed': np.random.choice(['No', 'Yes'], n_samples),
        'readmitted': np.random.choice(['NO', '<30', '>30'], n_samples, p=[0.5, 0.25, 0.25])
    }
    
    return pd.DataFrame(data)


@pytest.fixture
def sample_processed_data(sample_diabetic_data) -> pd.DataFrame:
    """Create sample processed data with encoded features."""
    df = sample_diabetic_data.copy()
    
    # Add some processed features
    df['age_numeric'] = df['age'].map({
        '[0-10)': 5, '[10-20)': 15, '[20-30)': 25, '[30-40)': 35, '[40-50)': 45,
        '[50-60)': 55, '[60-70)': 65, '[70-80)': 75, '[80-90)': 85, '[90-100)': 95
    })
    
    df['gender_encoded'] = df['gender'].map({'Male': 1, 'Female': 0})
    df['diabetesMed_encoded'] = df['diabetesMed'].map({'Yes': 1, 'No': 0})
    
    # Binary target
    df['readmitted_binary'] = (df['readmitted'] != 'NO').astype(int)
    
    # Multi-class target
    df['readmitted_multiclass'] = df['readmitted'].map({'NO': 0, '<30': 1, '>30': 2})
    
    return df


@pytest.fixture
def mock_model():
    """Create a mock ML model for testing."""
    model = Mock()
    model.predict.return_value = np.array([0, 1, 0, 1, 0])
    model.predict_proba.return_value = np.array([
        [0.8, 0.2], [0.3, 0.7], [0.9, 0.1], [0.4, 0.6], [0.7, 0.3]
    ])
    model.feature_importances_ = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
    return model


@pytest.fixture
def test_cache_manager(temp_directory) -> SmartCacheManager:
    """Create a cache manager for testing."""
    config = CacheConfig(
        max_memory_mb=32,
        max_disk_mb=64,
        cache_dir=str(temp_directory / "test_cache")
    )
    return SmartCacheManager(config)


@pytest.fixture
def test_config_manager(temp_directory) -> ConfigManager:
    """Create a config manager for testing."""
    config_dir = temp_directory / "configs"
    config_dir.mkdir(exist_ok=True)
    
    # Create test config file
    test_config = {
        "default": {
            "batch_size": 100,
            "n_features": 5,
            "n_trials": 2
        },
        "testing": {
            "batch_size": 50,
            "n_trials": 1
        }
    }
    
    import yaml
    with open(config_dir / "test.yaml", 'w') as f:
        yaml.dump(test_config, f)
    
    return ConfigManager(
        config_dir=config_dir,
        environment="testing",
        enable_hot_reload=False
    )


@pytest.fixture
def pipeline_config() -> PipelineConfig:
    """Create a test pipeline configuration."""
    return PipelineConfig(
        batch_size=100,
        n_features=5,
        n_trials=2,
        timeout_seconds=30,
        cv_folds=3,
        enable_numba=False,  # Disable for faster tests
        n_jobs=1  # Single thread for predictable tests
    )


@pytest.fixture
def feature_data(sample_processed_data) -> Dict[str, pd.DataFrame]:
    """Create feature data splits for testing."""
    df = sample_processed_data.copy()
    
    # Simple train/test split
    train_size = int(0.8 * len(df))
    
    return {
        'X_train': df.iloc[:train_size].select_dtypes(include=[np.number]),
        'X_test': df.iloc[train_size:].select_dtypes(include=[np.number]),
        'y_train': df.iloc[:train_size]['readmitted_binary'],
        'y_test': df.iloc[train_size:]['readmitted_binary']
    }


@pytest.fixture
def mock_mlflow():
    """Mock MLflow tracking for tests."""
    with patch('mlflow.start_run'), \
         patch('mlflow.log_param'), \
         patch('mlflow.log_metric'), \
         patch('mlflow.log_artifact'), \
         patch('mlflow.sklearn.log_model'), \
         patch('mlflow.end_run'):
        yield


@pytest.fixture
def mock_zenml():
    """Mock ZenML pipeline components for tests."""
    with patch('zenml.pipeline'), \
         patch('zenml.step'):
        yield


class TestDataBuilder:
    """Helper class for building test data with specific characteristics."""
    
    @staticmethod
    def create_imbalanced_data(n_samples: int = 1000, imbalance_ratio: float = 0.1) -> pd.DataFrame:
        """Create imbalanced dataset for testing SMOTE and class weighting."""
        np.random.seed(42)
        
        # Create features
        n_features = 10
        X = np.random.randn(n_samples, n_features)
        
        # Create imbalanced target
        n_minority = int(n_samples * imbalance_ratio)
        y = np.zeros(n_samples)
        y[:n_minority] = 1
        
        # Shuffle
        indices = np.random.permutation(n_samples)
        X = X[indices]
        y = y[indices]
        
        # Convert to DataFrame
        feature_names = [f'feature_{i}' for i in range(n_features)]
        df = pd.DataFrame(X, columns=feature_names)
        df['target'] = y
        
        return df
    
    @staticmethod
    def create_multiclass_data(n_samples: int = 1000, n_classes: int = 3) -> pd.DataFrame:
        """Create multiclass dataset for testing."""
        np.random.seed(42)
        
        n_features = 8
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, n_classes, n_samples)
        
        feature_names = [f'feature_{i}' for i in range(n_features)]
        df = pd.DataFrame(X, columns=feature_names)
        df['target'] = y
        
        return df


@pytest.fixture
def test_data_builder() -> TestDataBuilder:
    """Provide test data builder utility."""
    return TestDataBuilder()


# Performance testing fixtures
@pytest.fixture
def performance_monitor():
    """Monitor performance during tests."""
    import time
    import psutil
    
    start_time = time.time()
    process = psutil.Process()
    start_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    yield
    
    end_time = time.time()
    end_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    duration = end_time - start_time
    memory_increase = end_memory - start_memory
    
    # Log performance metrics
    print(f"\nTest Performance:")
    print(f"  Duration: {duration:.2f}s")
    print(f"  Memory increase: {memory_increase:.2f}MB")
    
    # Warn if test is slow or memory-intensive
    if duration > 30:
        print(f"  WARNING: Slow test (>{30}s)")
    if memory_increase > 100:
        print(f"  WARNING: High memory usage (>{100}MB increase)")


# Pytest markers for test categorization
pytest_plugins = []

def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line("markers", "slow: mark test as slow running")
    config.addinivalue_line("markers", "integration: mark test as integration test")
    config.addinivalue_line("markers", "unit: mark test as unit test")
    config.addinivalue_line("markers", "performance: mark test as performance test")
    config.addinivalue_line("markers", "gpu: mark test as requiring GPU")


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers automatically."""
    for item in items:
        # Mark slow tests
        if "slow" in item.nodeid or any(marker in item.name for marker in ["integration", "e2e"]):
            item.add_marker(pytest.mark.slow)
            
        # Mark unit tests
        if "test_unit" in item.nodeid or item.fspath.basename.startswith("test_unit"):
            item.add_marker(pytest.mark.unit)
            
        # Mark integration tests
        if "test_integration" in item.nodeid or item.fspath.basename.startswith("test_integration"):
            item.add_marker(pytest.mark.integration) 