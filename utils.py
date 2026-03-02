"""
Utility functions shared across pipeline modules.

This module provides common utilities for logging, file operations,
and other shared functionality to avoid code duplication.
"""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Union, Tuple, cast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from constants import DEFAULT_LOGS_DIR, DATA_DIR, LOGS_DIR, FEATURES_DIR, TRAINING_DIR, INFERENCE_DIR


def setup_logger(name: str, pipeline_name: Optional[str] = None, log_file: Optional[str] = None) -> logging.Logger:
    """Set up and configure a logger for a specific pipeline.
    
    Args:
        name: Name for the logger
        pipeline_name: Name of the pipeline this logger is for
        log_file: Optional log file name (without extension)
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(formatter)
    
    # Add console handler to logger
    logger.addHandler(console_handler)
    
    # Add file handler if specified
    if log_file:
        if pipeline_name:
            # Get pipeline-specific log directory
            from constants import get_pipeline_dirs
            dirs = get_pipeline_dirs(pipeline_name)
            log_dir = dirs['logs']
            log_dir.mkdir(parents=True, exist_ok=True)
        else:
            # Use default logs directory
            log_dir = DEFAULT_LOGS_DIR
            log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create file handler with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = log_dir / f"{log_file}_{timestamp}.log"
        
        file_handler = logging.FileHandler(file_path)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        
        # Add file handler to logger
        logger.addHandler(file_handler)
    
    # Prevent propagation to root logger to avoid duplicate messages
    logger.propagate = False
    
    return logger


def save_dict_to_json(data: Dict[str, Any], filepath: Union[str, Path]) -> None:
    """Save dictionary to JSON file.
    
    Args:
        data: Dictionary to save
        filepath: Path to save the JSON file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Load JSON file to dictionary.
    
    Args:
        filepath: Path to the JSON file
        
    Returns:
        Dictionary with loaded data
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    return cast(Dict[str, Any], data)


def plot_confusion_matrix(
    confusion_mat: np.ndarray,
    class_names: List[str],
    title: str,
    output_path: Union[str, Path],
    cmap: str = 'Blues',
    normalize: bool = True
) -> None:
    """Plot and save a confusion matrix.
    
    Args:
        confusion_mat: Confusion matrix array
        class_names: Names for the classes
        title: Plot title
        output_path: Path to save the plot
        cmap: Colormap to use
        normalize: Whether to normalize the confusion matrix
    """
    if normalize:
        confusion_mat = confusion_mat.astype('float') / confusion_mat.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        confusion_mat,
        annot=True,
        cmap=cmap,
        fmt='.2f' if normalize else 'd',
        xticklabels=class_names,
        yticklabels=class_names
    )
    
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def create_output_directories():
    """Create the canonical output directory structure."""
    for d in [DATA_DIR, LOGS_DIR, FEATURES_DIR, TRAINING_DIR, INFERENCE_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)


def split_dataset(
    df: pd.DataFrame,
    train_size: float = 0.6,
    validation_size: float = 0.2,
    test_size: float = 0.2,
    stratify_col: Optional[str] = None,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train, validation, and test sets.
    
    Args:
        df: Input dataframe
        train_size: Proportion of data for training
        validation_size: Proportion of data for validation
        test_size: Proportion of data for testing
        stratify_col: Column to use for stratified splitting
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (train, validation, test) dataframes
    """
    # Validate split proportions
    if abs(train_size + validation_size + test_size - 1.0) > 1e-10:
        raise ValueError(
            f"Split proportions must sum to 1.0, got {train_size + validation_size + test_size}"
        )
    
    # Prepare stratification
    stratify = df[stratify_col].values if stratify_col else None
    
    # First split: train vs (validation + test)
    temp_test_size = validation_size + test_size
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_test_size,
        stratify=stratify,
        random_state=random_state
    )
    
    # If using stratification, update stratify for second split
    if stratify_col:
        stratify = temp_df[stratify_col].values
    
    # Second split: validation vs test
    val_size = validation_size / temp_test_size
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_size),
        stratify=stratify,
        random_state=random_state
    )
    
    return train_df, val_df, test_df 