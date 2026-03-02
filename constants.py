"""
Constants used throughout the pipeline modules.

This module centralizes constants to avoid duplication and ensure consistency
across the feature, training, and inference pipelines.
"""

from typing import Dict, List, Final
from pathlib import Path
import logging

# Canonical output directories
OUTPUT_ROOT: Final[Path] = Path('output')
DATA_DIR: Final[Path] = OUTPUT_ROOT / 'data'         # All raw, processed, and drift data
LOGS_DIR: Final[Path] = OUTPUT_ROOT / 'logs'         # All logs from all steps
DEFAULT_LOGS_DIR: Final[Path] = LOGS_DIR             # Alias for backward compatibility
FEATURES_DIR: Final[Path] = OUTPUT_ROOT / 'features' # All generated features (original and drift)
TRAINING_DIR: Final[Path] = OUTPUT_ROOT / 'training' # All trained models and training artifacts
INFERENCE_DIR: Final[Path] = OUTPUT_ROOT / 'inference' # All inference results (original and drift)

# Remove all pipeline-specific and legacy paths

# Dataset names
PROCESSED_DATASET: Final[str] = 'processed'
SYNTHETIC_DATASET: Final[str] = 'synthetic'
DRIFT_DATASET: Final[str] = 'drift'
NO_INPATIENT_DATASET: Final[str] = 'no_inpatient'

# Target columns
TARGET_COLUMNS: Final[List[str]] = [
    'less_than_30day',
    'more_than_30day',
    'not_readmitted',
    'readmitted'
]

# Flag mapping for visualizations
FLAG_MAPPING: Final[Dict[str, str]] = {
    'less_than_30day': 'red',
    'more_than_30day': 'yellow',
    'not_readmitted': 'green'
}

# Standard feature sizes to test
FEATURE_SIZES: Final[List[int]] = [13, 20, 27]

# Random state for reproducibility
DEFAULT_RANDOM_STATE: Final[int] = 42

# Default model parameters
DEFAULT_N_ESTIMATORS: Final[int] = 100
DEFAULT_MAX_DEPTH: Final[int] = 5
DEFAULT_LEARNING_RATE: Final[float] = 0.1
DEFAULT_HIDDEN_SIZE: Final[int] = 256
DEFAULT_DROPOUT_RATE: Final[float] = 0.3
DEFAULT_BATCH_SIZE: Final[int] = 64
DEFAULT_EPOCHS: Final[int] = 30

# Default data split parameters
DEFAULT_TRAIN_SIZE: Final[float] = 0.6
DEFAULT_VALIDATION_SIZE: Final[float] = 0.2
DEFAULT_TEST_SIZE: Final[float] = 0.2

# Default feature set for the model
DEFAULT_FEATURE_SET: Final[List[str]] = [
    'number_inpatient', 
    'total_visits',
    'discharge_disposition_id',
    'time_in_hospital', 
    'age_numeric',
    'number_diagnoses', 
    'num_medications'
]

# Default feature selection parameters
DEFAULT_CORR_THRESHOLD: Final[float] = 0.8
DEFAULT_MAX_FEATURES: Final[int] = 27
DEFAULT_RECALL_WEIGHT: Final[float] = 0.6

# Default CPU usage
def get_default_n_jobs() -> int:
    """Get default number of jobs for parallel processing."""
    import multiprocessing
    return max(1, multiprocessing.cpu_count() - 4)

def get_pipeline_dirs(pipeline_name: str) -> Dict[str, Path]:
    """Get the appropriate directories for a specific pipeline.
    
    Args:
        pipeline_name: Name of the pipeline
        
    Returns:
        Dictionary with paths for data, logs, etc.
    """
    return {
        'data': DATA_DIR,
        'logs': LOGS_DIR,
        'features': FEATURES_DIR,
        'training': TRAINING_DIR,
        'inference': INFERENCE_DIR
    }

def configure_zenml_logging() -> None:
    """Configure ZenML logging to reduce verbosity."""
    # Reduce the verbosity of ZenML loggers
    logging.getLogger('zenml').setLevel(logging.WARNING)
    logging.getLogger('zenml.core').setLevel(logging.WARNING)
    logging.getLogger('zenml.io').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('matplotlib').setLevel(logging.WARNING) 