#!/usr/bin/env python3
"""
Feature Pipeline for Diabetic Readmission Prediction

This module handles feature selection, encoding, and scaling for the diabetic readmission prediction system.
It processes the engineered datasets from data_eng_pipeline.py and prepares them for model training.
"""

import os
import sys
import json
import joblib
import logging
import argparse
import multiprocessing
import datetime
import traceback
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Union, NamedTuple, Set, Any, TypedDict

# Data handling
import pandas as pd
import numpy as np
import numpy.typing as npt

# ML libraries
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif, f_classif
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, balanced_accuracy_score
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.multiclass import OneVsRestClassifier

# XGBoost
import xgboost as xgb

# Import optimizers from hpo module
from hpo import OptunaOptimizer
# Import distribution classes for hyperparameter spaces
from optuna.distributions import FloatDistribution, IntDistribution, CategoricalDistribution

# Import constants
from constants import DATA_DIR, TRAINING_DIR, LOGS_DIR, FEATURES_DIR, DEFAULT_FEATURE_SET

# Visualization
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator

# Import MLflow for experiment tracking
import mlflow
import mlflow.sklearn
import mlflow.xgboost

# Add global warning filter at the top level
import warnings
# Suppress XGBoost model saving format warning globally
warnings.filterwarnings(
    "ignore", 
    message="WARNING: /workspace/src/c_api/c_api.cc:1427: Saving model in the UBJSON format as default", 
    category=UserWarning
)

# Add SMOTE import after other ML imports
from sklearn.multiclass import OneVsRestClassifier

# Add SMOTE imports
from imblearn.over_sampling import SMOTE
from collections import Counter

# Add calibration import
from sklearn.calibration import CalibratedClassifierCV

# Constants
FEATURE_SIZES = [7]
TARGET_COLS = ['less_than_30day', 'not_readmitted']  # Default to binary classification
TARGET_COLS_MULTI = ['less_than_30day', 'more_than_30day', 'not_readmitted']  # Three-class classification
FLAG_MAPPING = {
    'less_than_30day': 'red',
    'more_than_30day': 'yellow',
    'not_readmitted': 'green'
}

# Type definitions
@dataclass
class ModelConfig:
    """Configuration for a model including hyperparameters."""
    name: str
    model_class: Any  # Could be more specific with Protocol
    base_params: Dict[str, Any]
    hpo_params: Dict[str, Any]  # For Optuna, maps param name to optuna distribution object

class ModelResults(TypedDict):
    model_name: str
    n_features: int 
    metrics: Dict[str, float]
    feature_names: List[str]
    confusion_matrix: npt.NDArray[np.float64]

# Function to handle scaling with proper dtype conversion
def safe_scale_transform(scaler: StandardScaler, data: pd.DataFrame, columns: List[str]) -> None:
    """Safely apply scaling transformation while preserving dtypes.
    
    Args:
        scaler: Fitted StandardScaler
        data: DataFrame to transform
        columns: Columns to scale
    """
    # Get original dtypes
    original_dtypes = {col: data[col].dtype for col in columns}
    
    # Create a copy to avoid the SettingWithCopyWarning
    temp_data = data[columns].copy().astype('float64')
    
    # Apply scaling
    scaled_data = scaler.transform(temp_data)
    
    # Update the data with scaled values, using .loc to avoid warnings
    for i, col in enumerate(columns):
        data.loc[:, col] = scaled_data[:, i].astype(original_dtypes[col])

def find_optimal_threshold(model, X_val, y_val):
    """Find the optimal threshold for a binary classifier."""
    if not hasattr(model, "predict_proba"):
        return 0.5  # Default threshold if model can't predict probabilities

    y_pred_proba = model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.01, 0.99, 100)
    best_score = 0
    best_threshold = 0.5

    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        score = balanced_accuracy_score(y_val, y_pred)
        if score > best_score:
            best_score = score
            best_threshold = threshold
            
    return best_threshold

class ModelTrainer:
    """Class for training and evaluating machine learning models."""
    
    # Class-level logger instance
    _logger = None
    
    def __init__(
        self,
        data_dir: str | Path = FEATURES_DIR, 
        output_dir: str | Path = Path(TRAINING_DIR) / "models",
        random_state: int = 77,
        dataset: str = 'dia_eng_data',
        use_sample: bool = False,
        sample_frac: float = 0.3,
        n_jobs: Optional[int] = -1,
        n_features: int = 7,
        n_trials: int = 50,
        timeout: int = 600,
        mlflow_tracking_uri: Optional[str] = None,
        experiment_name: str = "diabetic_readmission_experiment",
        fast_mode: bool = False,
        binary_classification: bool = False,
        use_smote: bool = False,  # Add SMOTE parameter
        smote_sampling_strategy: Union[str, float, Dict] = 'auto'  # Add SMOTE strategy parameter
    ):
        """Initialize the ModelTrainer.
        
        Args:
            data_dir: Directory containing feature data
            output_dir: Directory to save models and results
            random_state: Random seed for reproducibility
            dataset: Name of the dataset to use
            use_sample: Whether to use a sample of the data
            sample_frac: Fraction of data to sample if use_sample is True
            n_jobs: Number of jobs for parallel processing
            n_features: Number of features to select
            n_trials: Number of trials for hyperparameter optimization
            timeout: Timeout in seconds for hyperparameter optimization
            mlflow_tracking_uri: URI for MLflow tracking server
            experiment_name: Name of the MLflow experiment
            fast_mode: Whether to run in fast mode with fewer trials and plots
            binary_classification: Flag to handle binary classification
            use_smote: Whether to use SMOTE for handling class imbalance
            smote_sampling_strategy: Strategy for SMOTE resampling ('auto', 'minority', float ratio, or dict)
        """
        # Set up logger if not already set up
        if not hasattr(ModelTrainer, '_logger') or ModelTrainer._logger is None:
            ModelTrainer._logger = self._setup_logger()
        
        self.logger = ModelTrainer._logger
        
        # Convert paths to Path objects
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        
        # Set up model directory
        self.model_dir = self.output_dir
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Store configuration
        self.random_state = random_state
        self.dataset = dataset
        self.use_sample = use_sample
        self.sample_frac = sample_frac
        self.n_features = n_features
        self.binary_classification = binary_classification
        
        # Fast mode settings - reduce trials and timeout
        self.fast_mode = fast_mode
        if self.fast_mode:
            self.n_trials = min(5, n_trials)  # Reduce trials in fast mode
            self.timeout = min(60, timeout)   # Reduce timeout in fast mode
            self.logger.info("FAST MODE ENABLED: Reduced trials and timeout for quicker execution")
        else:
            self.n_trials = n_trials
            self.timeout = timeout
            
        self.experiment_name = experiment_name
        
        # Set up MLflow tracking
        if mlflow_tracking_uri:
            mlflow.set_tracking_uri(mlflow_tracking_uri)
        else:
            # Set default tracking URI to output/mlruns
            default_tracking_uri = str(Path(self.output_dir) / 'mlruns')
            mlflow.set_tracking_uri(default_tracking_uri)
            self.logger.info(f"Set MLflow tracking URI to: {default_tracking_uri}")
            
        mlflow.set_experiment(self.experiment_name)
        self.logger.info(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
        self.logger.info(f"MLflow experiment: {self.experiment_name}")
        
        # Set up number of parallel jobs
        # Fix the type error by using a default value for n_jobs if None
        if n_jobs is None:
            self.n_jobs = 1  # Default to single-threaded if None
            self.logger.info("Setting n_jobs to 1 (single-threaded) because None was passed")
        elif n_jobs == -1:
            self.n_jobs = multiprocessing.cpu_count()
            self.logger.info(f"Using all available CPU cores ({self.n_jobs})")
        else:
            self.n_jobs = n_jobs
            
        # Initialize the data files
        self.train_data = None
        self.test_data = None
        self.val_data = None
        
        # Set seed for reproducibility
        np.random.seed(self.random_state)
        
        # Initialize the models
        self.models = self._initialize_models()
        
        # Log initialization
        self.logger.info("ModelTrainer initialized with:")
        self.logger.info(f"  - dataset: {self.dataset}")
        self.logger.info(f"  - random_state: {self.random_state}")
        self.logger.info(f"  - n_jobs: {self.n_jobs}")
        self.logger.info(f"  - n_features: {self.n_features}")
        self.logger.info(f"  - n_trials: {self.n_trials}")
        self.logger.info(f"  - timeout: {self.timeout}s")
        self.logger.info(f"  - binary_classification: {self.binary_classification}")
        
        # Display info about the dataset being used
        self.logger.info(f"Using dataset: {self.dataset}")
        self.logger.info(f"Use sample: {self.use_sample} (frac={self.sample_frac if self.use_sample else 'N/A'})")
        self.logger.info(f"Data directory: {self.data_dir}")
        self.logger.info(f"Model output directory: {self.model_dir}")
        
        # Store configuration
        self.binary_classification = binary_classification
        self.target_cols = TARGET_COLS if binary_classification else TARGET_COLS_MULTI
        
        # Store SMOTE configuration
        self.use_smote = use_smote
        self.smote_sampling_strategy = smote_sampling_strategy
        
        # Log SMOTE configuration
        if self.use_smote:
            self.logger.info(f"SMOTE enabled with strategy: {self.smote_sampling_strategy}")

    def _setup_logger(self) -> logging.Logger:
        """Set up logging configuration.
        
        Returns:
            Configured logger instance
        """
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        
        # Avoid duplicate handlers if logger already exists
        if logger.handlers:
            # Clear existing handlers to avoid duplicates
            logger.handlers.clear()
        
        # Create console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Create logs directory
        log_dir = LOGS_DIR
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create file handler with a single timestamp
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        file_handler = logging.FileHandler(
            log_dir / f'training_{timestamp}.log'
        )
        file_handler.setLevel(logging.INFO)
        
        # Create formatter and add to handlers
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)
        
        # Add handlers to logger
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
        
        # Prevent propagation to root logger to avoid duplicate logs
        logger.propagate = False
        
        return logger

    def _initialize_models(self) -> Dict[str, ModelConfig]:
        """Initialize model configurations with default hyperparameters."""
        models = {}
        
        # Logistic Regression
        models['logistic_regression'] = ModelConfig(
            name='logistic_regression',
            model_class=LogisticRegression,
            base_params={
                'max_iter': 1000,
                'random_state': self.random_state,
                'class_weight': 'balanced'
            },
            hpo_params={
                'C': FloatDistribution(0.001, 10.0, log=True),
                'penalty': CategoricalDistribution(['l1', 'l2', 'elasticnet', None]),
                'solver': CategoricalDistribution(['liblinear', 'saga', 'lbfgs']),
                'l1_ratio': FloatDistribution(0.0, 1.0),
                'class_weight': CategoricalDistribution(['balanced', None])
            }
        )
        
        # K-Nearest Neighbors
        models['knn'] = ModelConfig(
            name='knn',
            model_class=KNeighborsClassifier,
            base_params={},
            hpo_params={
                'n_neighbors': IntDistribution(1, 20),
                'weights': CategoricalDistribution(['uniform', 'distance']),
                'p': IntDistribution(1, 2),
                'leaf_size': IntDistribution(10, 50)
            }
        )
        
        # Random Forest
        models['random_forest'] = ModelConfig(
            name='random_forest',
            model_class=RandomForestClassifier,
            base_params={
                'random_state': self.random_state,
                'class_weight': 'balanced'
            },
            hpo_params={
                'n_estimators': IntDistribution(50, 300),
                'max_depth': IntDistribution(3, 20),
                'min_samples_split': IntDistribution(2, 20),
                'min_samples_leaf': IntDistribution(1, 10),
                'max_features': CategoricalDistribution(['sqrt', 'log2', None]),
                'bootstrap': CategoricalDistribution([True, False]),
                'class_weight': CategoricalDistribution(['balanced', 'balanced_subsample', None])
            }
        )
        
        # Gradient Boosting
        models['gradient_boosting'] = ModelConfig(
            name='gradient_boosting',
            model_class=GradientBoostingClassifier,
            base_params={
                'random_state': self.random_state
            },
            hpo_params={
                'n_estimators': IntDistribution(50, 300),
                'learning_rate': FloatDistribution(0.01, 0.3, log=True),
                'max_depth': IntDistribution(3, 10),
                'min_samples_split': IntDistribution(2, 20),
                'min_samples_leaf': IntDistribution(1, 10),
                'subsample': FloatDistribution(0.5, 1.0),
                'max_features': CategoricalDistribution(['sqrt', 'log2', None])
            }
        )
        
        # Decision Tree (faster replacement for SVC)
        models['decision_tree'] = ModelConfig(
            name='decision_tree',
            model_class=DecisionTreeClassifier,
            base_params={
                'random_state': self.random_state,
                'class_weight': 'balanced'
            },
            hpo_params={
                'max_depth': IntDistribution(3, 20),
                'min_samples_split': IntDistribution(2, 20),
                'min_samples_leaf': IntDistribution(1, 10),
                'max_features': CategoricalDistribution(['sqrt', 'log2', None]),
                'criterion': CategoricalDistribution(['gini', 'entropy']),
                'class_weight': CategoricalDistribution(['balanced', None])
            }
        )
        
        # Extra Trees
        models['extra_trees'] = ModelConfig(
            name='extra_trees',
            model_class=ExtraTreesClassifier,
            base_params={
                'random_state': self.random_state,
                'class_weight': 'balanced'
            },
            hpo_params={
                'n_estimators': IntDistribution(50, 300),
                'max_depth': IntDistribution(3, 20),
                'min_samples_split': IntDistribution(2, 20),
                'min_samples_leaf': IntDistribution(1, 10),
                'max_features': CategoricalDistribution(['sqrt', 'log2', None]),
                'bootstrap': CategoricalDistribution([True, False]),
                'class_weight': CategoricalDistribution(['balanced', 'balanced_subsample', None])
            }
        )
        
        # XGBoost
        models['xgboost'] = ModelConfig(
            name='xgboost',
            model_class=xgb.XGBClassifier,
            base_params={
                'random_state': self.random_state,
                'eval_metric': 'logloss',
                'tree_method': 'hist'  # More memory efficient
            },
            hpo_params={
                'n_estimators': IntDistribution(50, 300),
                'learning_rate': FloatDistribution(0.01, 0.3, log=True),
                'max_depth': IntDistribution(3, 10),
                'subsample': FloatDistribution(0.5, 1.0),
                'colsample_bytree': FloatDistribution(0.5, 1.0),
                'min_child_weight': IntDistribution(1, 10),
                'gamma': FloatDistribution(0.0, 1.0),
                'objective': CategoricalDistribution(['binary:logistic', 'multi:softproba']),
                'num_class': IntDistribution(2, 3),
                'scale_pos_weight': FloatDistribution(1.0, 10.0)
            }
        )
        
        # Remove LightGBM configuration
        
        return models

    def optimize_hyperparameters(
        self,
        model_config: ModelConfig,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.DataFrame] = None,
        timeout: int = 300
    ) -> Tuple[Any, Dict[str, Any]]:
        """Optimize hyperparameters for a model using OptunaOptimizer from hpo.py."""
        model_class_to_check = model_config.model_class
        if not hasattr(model_class_to_check, 'fit'):
             raise TypeError("Model class must have a 'fit' method")
 
        if X_train.empty or y_train.empty:
            raise ValueError("Training data cannot be empty")
 
        self.logger.info(f"Optimizing hyperparameters for {model_config.name} using Optuna via hpo.py...")
        
        # Special handling for XGBoost in binary classification mode
        if model_config.name == 'xgboost' and self.binary_classification:
            # Ensure num_class is None for binary classification
            if 'num_class' in model_config.base_params:
                model_config.base_params = model_config.base_params.copy()  # Avoid modifying original
                del model_config.base_params['num_class']
                self.logger.info("Removed num_class parameter for binary XGBoost model")
                
            # Make sure objective is set correctly
            if model_config.base_params.get('objective') != 'binary:logistic':
                model_config.base_params = model_config.base_params.copy()  # Avoid modifying original
                model_config.base_params['objective'] = 'binary:logistic'
                self.logger.info("Set objective to 'binary:logistic' for binary XGBoost model")
        
        # Create a cleaned input example that can be reused
        input_example = X_train.iloc[0:1].copy().fillna(0)
 
        # Create a nested MLflow run for the hyperparameter optimization
        with mlflow.start_run(run_name=f"{model_config.name}_hpo", nested=True) as hpo_run:
            # Log HPO configuration
            mlflow.log_params({
                "n_trials": self.n_trials,
                "timeout": self.timeout,
                "cv_folds": 5,
                "model_type": model_config.name,
                "dataset": self.dataset,
                "binary_classification": self.binary_classification
            })
                
            # Create the optimizer from the imported OptunaOptimizer class
            optimizer = OptunaOptimizer(
                model_config=model_config,
                X_train=X_train,
                y_train=y_train,
                n_trials=self.n_trials,
                timeout=self.timeout,
                cv_folds=5,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                binary_classification=self.binary_classification  # Ensure this flag is passed
            )

            # Run optimization - the OptunaOptimizer class handles logging internally
            best_model, best_params = optimizer.optimize()
            
            # Log best parameters found by HPO
            mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
            
            # If HPO created its own run, properly log the best model with signature
            try:
                # Type check to prevent "str has no attribute predict" error
                if not hasattr(best_model, 'predict'):
                    self.logger.error(f"Model of type {type(best_model)} does not have predict method")
                    raise AttributeError(f"Model {model_config.name} does not have predict method")
                
                # Get prediction for the example
                try:
                    pred_example = best_model.predict(input_example)
                    
                    # Create signature
                    signature = mlflow.models.infer_signature(
                        input_example, 
                        pred_example
                    )
                    
                    # Log the best model with signature and input example
                    if model_config.name.startswith('xgboost'):
                        mlflow.xgboost.log_model(
                            best_model, 
                            "best_hpo_model",
                            signature=signature,
                            input_example=input_example,
                            model_format="json"  # Explicitly specify JSON format
                        )
                        self.logger.info("Saved XGBoost model with signature and JSON format")
                    else:
                        mlflow.sklearn.log_model(
                            best_model, 
                            "best_hpo_model",
                            signature=signature,
                            input_example=input_example
                        )
                        self.logger.info("Saved sklearn model with signature")
                except Exception as pred_error:
                    # Failed to create prediction, log without signature
                    self.logger.warning(f"Failed to get prediction for signature: {pred_error}")
                    
                    # Fall back to logging without signature
                    if model_config.name.startswith('xgboost'):
                        mlflow.xgboost.log_model(
                            best_model, 
                            "best_hpo_model",
                            model_format="json"  # Explicitly specify JSON format
                        )
                        self.logger.warning("Saved XGBoost model without signature but with JSON format")
                    else:
                        mlflow.sklearn.log_model(best_model, "best_hpo_model")
                        self.logger.warning("Saved sklearn model without signature")
            except Exception as e:
                self.logger.warning(f"Could not log best HPO model: {e}")
                self.logger.debug(traceback.format_exc())
            
        return best_model, best_params

    def _create_default_model(
        self,
        model_class,
        X_train,
        y_train
    ) -> Tuple[Any, Dict[str, Any]]:
        """Create a default model with base parameters when optimization fails.
        
        Args:
            model_class: Scikit-learn compatible model class
            X_train: Training features
            y_train: Training targets
        
        Returns:
            Tuple of (model, parameters)
        """
        default_params = {}
        
        # Only add random_state parameter for models that support it
        if hasattr(model_class, '__name__'):
            random_state_models = ['RandomForestClassifier', 'ExtraTreesClassifier', 'XGBClassifier', 
                                 'LogisticRegression', 'GradientBoostingClassifier']
            if any(model_name in model_class.__name__ for model_name in random_state_models):
                default_params['random_state'] = self.random_state
        
        # Only add n_jobs parameter for models that support it
        if hasattr(model_class, '__name__'):
            parallel_models = ['RandomForestClassifier', 'ExtraTreesClassifier', 'XGBClassifier']
            if any(model_name in model_class.__name__ for model_name in parallel_models):
                default_params['n_jobs'] = self.n_jobs
        
        model = model_class(**default_params)
        model.fit(X_train, y_train)
        
        return model, default_params

    def _apply_smote(self, X: pd.DataFrame, y: Union[pd.Series, pd.DataFrame]) -> Tuple[pd.DataFrame, Union[pd.Series, pd.DataFrame]]:
        """Apply SMOTE to handle class imbalance.
        
        Args:
            X: Feature DataFrame
            y: Target Series or DataFrame
            
        Returns:
            Tuple of (resampled features, resampled targets)
        """
        try:
            # Log original class distribution
            if isinstance(y, pd.DataFrame):
                original_dist = y.sum().to_dict()
            else:
                original_dist = Counter(y)
            self.logger.info(f"Original class distribution: {original_dist}")
            
            # Initialize SMOTE - removed the n_jobs parameter as it's not supported
            smote = SMOTE(
                sampling_strategy=self.smote_sampling_strategy,
                random_state=self.random_state
            )
            
            # Apply SMOTE
            X_resampled, y_resampled = smote.fit_resample(X, y)
            
            # Convert back to DataFrame/Series with original column names
            X_resampled = pd.DataFrame(X_resampled, columns=X.columns)
            if isinstance(y, pd.DataFrame):
                y_resampled = pd.DataFrame(y_resampled, columns=y.columns)
            else:
                y_resampled = pd.Series(y_resampled, name=y.name)
            
            # Log new class distribution
            if isinstance(y_resampled, pd.DataFrame):
                new_dist = y_resampled.sum().to_dict()
            else:
                new_dist = Counter(y_resampled)
            self.logger.info(f"Resampled class distribution: {new_dist}")
            
            return X_resampled, y_resampled
            
        except Exception as e:
            self.logger.error(f"Error applying SMOTE: {str(e)}")
            self.logger.error(traceback.format_exc())
            # Return original data if SMOTE fails
            return X, y

    def run_models(self, models: List[str]) -> Dict[str, Any]:
        """Run all specified models and return the results.
        
        Args:
            models: List of model names to run
            
        Returns:
            Dictionary of model results
        """
        self.logger.info(f"Running models: {models}")
        
        # Temporarily suppress the specific MLflow warning during the entire run
        # This is not ideal but will hide the warning if we can't fix the root cause
        import warnings
        warnings.filterwarnings(
            "ignore", 
            message="Model logged without a signature and input example", 
            category=UserWarning
        )
        
        # In fast mode, skip extra_trees as it's similar to random_forest but slower
        if hasattr(self, 'fast_mode') and self.fast_mode and 'extra_trees' in models:
            self.logger.info("Fast mode: Skipping 'extra_trees' model as it's similar to Random Forest but slower")
            models = [m for m in models if m != 'extra_trees']
        
        # Check if requested models are valid
        for model in models:
            if model not in self.models:
                self.logger.warning(f"Model '{model}' not found in available models:")
                self.logger.warning(f"Available models: {list(self.models.keys())}")
                
        # Filter to only valid models
        valid_models = [m for m in models if m in self.models]
        if not valid_models:
            self.logger.error("No valid models specified")
            return {}
            
        self.logger.info(f"Valid models to run: {valid_models}")
        
        # Load the train/test/val data (assumes feature pipeline saved scaled data)
        try:
            train_data, test_data, val_data = self.load_data()
        except FileNotFoundError as e:
            self.logger.error(f"Failed to load data: {e}")
            return {}
            
        if train_data.empty or test_data.empty or val_data.empty:
            self.logger.error("Train, test, or validation data is empty")
            return {}
            
        # Get target columns from data (usually 'less_than_30day', 'more_than_30day', 'not_readmitted')
        target_columns = [col for col in TARGET_COLS if col in train_data.columns]
        if not target_columns:
            self.logger.error(f"No target columns found in data. Expected one of: {TARGET_COLS}")
            return {}
            
        self.logger.info(f"Using target columns: {target_columns}")
        
        # Select top N features based on importance
        try:
            # Feature selection is now primarily handled in feature_pipeline.py
            # Here, we just need to ensure we use the columns present in the loaded data.
            # For now, we will use the centralized feature set from constants.
            feature_names = DEFAULT_FEATURE_SET
            
            # Verify that all requested features are available in the dataset
            missing_features = [f for f in feature_names if f not in train_data.columns]
            if missing_features:
                self.logger.error(f"Missing required features in the dataset: {missing_features}")
                # Fallback to available features if some are missing
                available_features = [f for f in feature_names if f in train_data.columns]
                if not available_features:
                    raise ValueError("None of the required features are available in the dataset.")
                self.logger.warning(f"Using the subset of available features: {available_features}")
                feature_names = available_features

        except Exception as e:
            self.logger.error(f"Error during feature selection/preparation: {e}")
            self.logger.error(traceback.format_exc())
            return {}
            
        if not feature_names:
            self.logger.error("No features selected")
            return {}
            
        # Prepare feature and target dataframes
        X_train = train_data[feature_names]
        
        # For binary classification, convert to single column of 0/1 values
        if self.binary_classification and len(target_columns) == 2:
            # Use the 'less_than_30day' column for binary prediction (1 = <30 day readmission, 0 = not/other)
            y_train = train_data['less_than_30day'].astype(int)
            self.logger.info("Using binary classification with single target column 'less_than_30day'")
            
            # Calculate scale_pos_weight for XGBoost
            neg_count = y_train.value_counts()[0]
            pos_count = y_train.value_counts()[1]
            if pos_count > 0:
                scale_pos_weight = neg_count / pos_count
                self.logger.info(f"Calculated scale_pos_weight for XGBoost: {scale_pos_weight:.2f}")
                self.models['xgboost'].base_params['scale_pos_weight'] = scale_pos_weight

        else:
            # Multi-class case or fallback
            y_train = train_data[target_columns]
            self.logger.info(f"Using multi-class classification with {len(target_columns)} target columns")
        
        X_test = test_data[feature_names]
        if self.binary_classification and len(target_columns) == 2:
            y_test = test_data['less_than_30day'].astype(int)
        else:
            y_test = test_data[target_columns]
        
        X_val = val_data[feature_names]
        if self.binary_classification and len(target_columns) == 2:
            y_val = val_data['less_than_30day'].astype(int)
        else:
            y_val = val_data[target_columns]
        
        self.logger.info(f"Training data shape: {X_train.shape}")
        self.logger.info(f"Test data shape: {X_test.shape}")
        self.logger.info(f"Validation data shape: {X_val.shape}")
        
        # --- Data Scaling --- 
        # Scaling should have been done by feature_pipeline.py. 
        # Verify data looks scaled (mean ~0, std ~1 for non-binary cols)
        # If not, apply scaling here (but ideally it's done earlier)
        if not np.allclose(X_train.select_dtypes(include=np.number).mean().mean(), 0, atol=0.1):
            self.logger.warning("Training data does not appear to be scaled (mean far from 0). Applying StandardScaler.")
            scaler = StandardScaler()
            # Fit only on non-binary numeric columns
            numeric_cols_to_scale = [col for col in X_train.select_dtypes(include=np.number).columns if X_train[col].nunique() > 2]
            if numeric_cols_to_scale:
                X_train_to_scale = X_train[numeric_cols_to_scale].fillna(X_train[numeric_cols_to_scale].mean())
                scaler.fit(X_train_to_scale)
                
                # Apply scaling using the safe function
                safe_scale_transform(scaler, X_train, numeric_cols_to_scale)
                safe_scale_transform(scaler, X_test, numeric_cols_to_scale)
                safe_scale_transform(scaler, X_val, numeric_cols_to_scale)
                
                self.logger.info(f"Applied scaling to {len(numeric_cols_to_scale)} columns.")
            else:
                 self.logger.warning("No columns found suitable for scaling.")
        else:
            self.logger.info("Data appears to be already scaled.")
        # --- End Data Scaling --- 
        
        # Initialize results dictionary
        results = {}
        
        # Initialize best model metrics
        best_model_name = None
        best_model_metrics = None
        best_model_score = -float('inf')
        best_model_obj = None
        
        # Prepare an input example that will be reused for MLflow logging
        # Use the first few rows of the test set and ensure it's clean
        mlflow_input_example = X_test.iloc[0:1].copy()
        mlflow_input_example = mlflow_input_example.fillna(0)  # Fill any NaNs for consistent signatures
        # Convert integer columns to float64 to avoid MLflow schema warnings about missing values
        int_cols = mlflow_input_example.select_dtypes(include=['int', 'int32', 'int64']).columns
        mlflow_input_example[int_cols] = mlflow_input_example[int_cols].astype('float64')
        
        # Add helper method for logging models with proper signatures
        def log_model_with_signature(model_obj, model_type, artifact_path, register_model_name=None):
            """Helper function to properly log models with signatures and handle errors consistently"""
            try:
                # Verify model has predict method
                if not hasattr(model_obj, 'predict'):
                    self.logger.warning(f"Model of type {type(model_obj)} does not have predict method")
                    raise AttributeError(f"Model {model_type} lacks predict method")
                
                # Try to get predictions for the example
                try:
                    example_pred = model_obj.predict(mlflow_input_example)
                    
                    # Create signature
                    signature = mlflow.models.infer_signature(
                        mlflow_input_example, 
                        example_pred
                    )
                    
                    # Log with full signature and input example
                    if model_type.startswith('xgboost'):
                        mlflow.xgboost.log_model(
                            model_obj, 
                            artifact_path,
                            signature=signature,
                            input_example=mlflow_input_example,
                            model_format="json",  # Explicitly specify JSON format
                            registered_model_name=register_model_name
                        )
                    else:
                        mlflow.sklearn.log_model(
                            model_obj, 
                            artifact_path,
                            signature=signature,
                            input_example=mlflow_input_example,
                            registered_model_name=register_model_name
                        )
                    self.logger.info(f"Logged {model_type} model with signature and input example")
                    return True
                    
                except Exception as pred_error:
                    # Failed to create prediction for signature
                    self.logger.warning(f"Failed to create prediction for signature: {pred_error}")
                    
                    # Fall back to logging without signature
                    if model_type.startswith('xgboost'):
                        mlflow.xgboost.log_model(
                            model_obj, 
                            artifact_path,
                            model_format="json",  # Explicitly specify JSON format
                            registered_model_name=register_model_name
                        )
                    else:
                        mlflow.sklearn.log_model(
                            model_obj, 
                            artifact_path,
                            registered_model_name=register_model_name
                        )
                    self.logger.warning(f"Logged {model_type} model without signature (prediction failed)")
                    return False
                    
            except Exception as e:
                self.logger.error(f"Failed to log model: {e}")
                self.logger.debug(traceback.format_exc())
                return False
        
        # Start an MLflow parent run for this training session
        with mlflow.start_run(run_name=f"training_run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}") as parent_run:
            # Log overall training parameters
            mlflow.log_params({
                "dataset": self.dataset,
                "random_state": self.random_state,
                "n_features": self.n_features,
                "n_trials": self.n_trials,
                "timeout": self.timeout,
                "models": ",".join(valid_models),
                "feature_names": ",".join(feature_names[:10]) + ("..." if len(feature_names) > 10 else ""),
                "fast_mode": hasattr(self, 'fast_mode') and self.fast_mode
            })
            
            # After preparing X_train and y_train, add SMOTE if enabled
            if self.use_smote:
                self.logger.info("Applying SMOTE to training data...")
                X_train, y_train = self._apply_smote(X_train, y_train)
                self.logger.info(f"SMOTE completed. New training data shape: {X_train.shape}")
            
            # Train each model
            for model_name in valid_models:
                self.logger.info(f"Training model: {model_name}")
                
                try:
                    # Start a child run for this specific model
                    with mlflow.start_run(run_name=model_name, nested=True) as child_run:
                        # Log the features being used
                        mlflow.log_param("feature_names", ",".join(feature_names[:10]) + ("..." if len(feature_names) > 10 else ""))
                        mlflow.log_param("n_features", len(feature_names))
                        
                        # Get model configuration
                        model_config = self.models[model_name]
                        
                        # Log base parameters
                        for param_name, param_value in model_config.base_params.items():
                            if param_value is not None:
                                mlflow.log_param(f"base_{param_name}", param_value)
                        
                        # Optimize hyperparameters using OptunaOptimizer
                        # Pass the full training data (X_train, y_train) for Optuna's internal CV
                        best_model, best_params = self.optimize_hyperparameters(
                            model_config=model_config,
                            X_train=X_train, # Pass full scaled training data
                            y_train=y_train, # Pass full training target
                            X_val=X_val, # Pass validation data from feature pipeline
                            y_val=y_val, # Pass validation target from feature pipeline
                            timeout=self.timeout
                        )
                        
                        # Log the best parameters found by the optimizer
                        for param_name, param_value in best_params.items():
                            if param_value is not None:
                                try:
                                    mlflow.log_param(f"best_{param_name}", param_value)
                                except Exception as e:
                                    self.logger.warning(f"Could not log parameter {param_name}={param_value}: {e}")
                        
                        # The optimize_hyperparameters now returns the *final* best model trained on all data
                        # So, no need to train again here.
                        model = best_model # Use the model returned by the optimizer
                        
                        # Evaluate on test data (scaled)
                        metrics = self.evaluate_model(
                            model=model,
                            X_test=X_test,
                            y_test=y_test,
                            model_name=model_name,
                            dataset_name=self.dataset,
                            X_train=X_train,
                            y_train=y_train,
                            cv_folds=5
                        )
                        
                        # Log metrics to MLflow
                        for metric_name, metric_value in metrics.items():
                            if metric_name != 'confusion_matrix' and not isinstance(metric_value, np.ndarray):
                                try:
                                    if isinstance(metric_value, (int, float)):
                                        mlflow.log_metric(metric_name, float(metric_value))
                                except Exception as e:
                                    self.logger.warning(f"Could not log metric {metric_name}={metric_value}: {e}")
                        
                        # Save model to MLflow using our helper method
                        log_success = log_model_with_signature(
                            model_obj=model,
                            model_type=model_name,
                            artifact_path="model"
                        )
                        
                        if log_success:
                            self.logger.info(f"Successfully logged {model_name} model to MLflow with signature")
                        else:
                            self.logger.warning(f"Logged {model_name} model to MLflow without signature (fallback)")
                        
                        # Save model results
                        model_results = ModelResults(
                            model_name=model_name,
                            n_features=len(feature_names),
                            metrics=metrics,
                            feature_names=feature_names,
                            confusion_matrix=metrics.get('confusion_matrix', np.array([]))
                        )
                        
                        results[model_name] = model_results
                        
                        # Find optimal threshold on validation set
                        optimal_threshold = find_optimal_threshold(model, X_val, y_val)
                        self.logger.info(f"Optimal threshold for {model_name}: {optimal_threshold:.4f}")
                        
                        # Generate plots - fewer in fast mode
                        self.generate_important_plots(
                            model=model,
                            X_train=X_train, # Pass scaled data
                            y_train=y_train,
                            X_test=X_test, # Pass scaled data
                            y_test=y_test,
                            model_name=model_name,
                            dataset_name=self.dataset
                        )
                        
                        # Update best model if this one is better
                        model_balanced_accuracy = metrics.get('balanced_accuracy', 0.0)
                        if model_balanced_accuracy > best_model_score:
                            best_model_score = model_balanced_accuracy
                            best_model_name = model_name
                            best_model_metrics = metrics
                            best_model_obj = model
                            
                            # Log the best model so far indicator
                            mlflow.set_tag("best_model_so_far", "true")
                        
                        # Save the trained model
                        self.save_model(
                            model,
                            model_name=model_name,
                            dataset_name=self.dataset,
                            feature_names=feature_names,
                            params=best_params,
                            is_best=False
                        )
                        
                        # Plot results for this model
                        self.plot_results(model_results, prefix=f"{model_name}_")
                        
                except Exception as e:
                    self.logger.error(f"Error training model {model_name}: {e}")
                    self.logger.error(traceback.format_exc())
                    continue
            
            # Log the best model overall
            if best_model_name is not None:
                mlflow.log_param("best_model", best_model_name)
                mlflow.log_metric("best_balanced_accuracy", best_model_score)
                
                # Register the best model in MLflow using our helper method
                log_success = log_model_with_signature(
                    model_obj=best_model_obj,
                    model_type=best_model_name,
                    artifact_path="best_model",
                    register_model_name=f"{self.dataset}_best_model"
                )
                
                if log_success:
                    self.logger.info(f"Successfully registered best model: {self.dataset}_best_model with signature")
                else:
                    self.logger.warning(f"Registered best model: {self.dataset}_best_model without signature (fallback)")
        
        # Save the best model separately
        if best_model_name is not None:
            self.logger.info(f"Best model: {best_model_name} with balanced_accuracy score: {best_model_score:.4f}")
            
            # Find and save optimal threshold for the best model
            best_optimal_threshold = find_optimal_threshold(best_model_obj, X_val, y_val)
            self.logger.info(f"Best model optimal threshold: {best_optimal_threshold:.4f}")
            
            # Save as the best model
            self.save_model(
                best_model_obj,
                model_name="best_model",
                dataset_name=self.dataset,
                feature_names=feature_names,
                params=best_params,
                is_best=True
            )
            
            # Also save model performance metrics
            best_metrics_file = self.model_dir / self.dataset / "best_model_metrics.json"
            os.makedirs(os.path.dirname(best_metrics_file), exist_ok=True)

            def convert_to_serializable(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.number):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                else:
                    return obj

            best_model_metrics_serializable = convert_to_serializable(best_model_metrics)
            
            # Create enhanced model info with more details
            best_model_info = {
                'model_name': best_model_name,
                'metrics': best_model_metrics_serializable,
                'feature_names': feature_names,
                'n_features': len(feature_names),
                'model_type': type(best_model_obj).__name__,
                'binary_classification': self.binary_classification,
                'use_smote': self.use_smote,
                'smote_strategy': str(self.smote_sampling_strategy),
                'params': self.get_model_params(best_model_obj),
                'timestamp': datetime.datetime.now().isoformat(),
                'description': f"Best model from training on {self.dataset}",
                'optimal_threshold': best_optimal_threshold
            }
            
            with open(best_metrics_file, 'w') as f:
                json.dump(best_model_info, f, indent=2)
                
            # Create a more readable summary file
            summary_file = self.model_dir / f"best_model_summary.txt"
            with open(summary_file, 'w') as f:
                f.write(f"===== BEST MODEL SUMMARY =====\n")
                f.write(f"Model Type: {best_model_name}\n")
                f.write(f"Implementation: {type(best_model_obj).__name__}\n")
                f.write(f"Dataset: {self.dataset}\n")
                f.write(f"Binary Classification: {self.binary_classification}\n")
                f.write(f"SMOTE Used: {self.use_smote}\n")
                f.write(f"Training Time: {datetime.datetime.now().isoformat()}\n\n")
                
                f.write(f"PERFORMANCE METRICS:\n")
                f.write(f"Balanced Accuracy: {best_model_score:.4f}\n")
                for metric_name, metric_value in best_model_metrics.items():
                    if isinstance(metric_value, (int, float)):
                        f.write(f"{metric_name}: {metric_value:.4f}\n")
                
                f.write(f"\nMODEL PARAMETERS:\n")
                for param_name, param_value in self.get_model_params(best_model_obj).items():
                    f.write(f"{param_name}: {param_value}\n")
                
                f.write(f"\nFEATURES USED ({len(feature_names)}):\n")
                for feature in feature_names:
                    f.write(f"- {feature}\n")
            
            # Print a detailed summary to console
            self.logger.info("=" * 60)
            self.logger.info(f"BEST MODEL: {best_model_name}")
            self.logger.info(f"Model Type: {type(best_model_obj).__name__}")
            self.logger.info(f"Balanced Accuracy: {best_model_score:.4f}")
            self.logger.info(f"Features Used: {len(feature_names)}")
            if 'confusion_matrix' in best_model_metrics:
                cm = best_model_metrics['confusion_matrix']
                self.logger.info(f"Confusion Matrix:")
                for row in cm:
                    self.logger.info(f"  {row}")
            self.logger.info(f"Summary saved to: {summary_file}")
            self.logger.info("=" * 60)
                
            # Generate plots for the best model (using scaled data)
            self.generate_important_plots(
                model=best_model_obj,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                model_name="best_model",
                dataset_name=self.dataset
            )
        else:
            self.logger.warning("No best model identified")
            
        return results

    def evaluate_model(
        self,
        model,
        X_test: pd.DataFrame,
        y_test: Union[pd.DataFrame, pd.Series, np.ndarray], # Allow flexible input type
        model_name: str,
        dataset_name: str,
        X_train: Optional[pd.DataFrame] = None,
        y_train: Optional[Union[pd.DataFrame, pd.Series, np.ndarray]] = None, # Allow flexible input type
        cv_folds: int = 5
    ) -> Dict[str, float]:
        """Evaluate a trained model on test data.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            model_name: Name of the model
            dataset_name: Name of the dataset
            X_train: Optional training features for cross-validation
            y_train: Optional training targets for cross-validation
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary of evaluation metrics
        """
        self.logger.info(f"Evaluating {model_name} on {dataset_name}")
        
        try:
            # Ensure y_test is a 1D numpy array of integers
            y_test_1d = self._ensure_1d_target(y_test)
            self.logger.debug(f"y_test_1d shape: {y_test_1d.shape}, dtype: {y_test_1d.dtype}")
            
            # Get predictions
            y_pred = model.predict(X_test)
            
            # Ensure y_pred is also a 1D numpy array of integers
            if isinstance(y_pred, pd.DataFrame) or isinstance(y_pred, pd.Series):
                y_pred = y_pred.values
            if y_pred.ndim > 1 and y_pred.shape[1] == 1:
                y_pred = y_pred.flatten()
            y_pred = y_pred.astype(int)
            self.logger.debug(f"y_pred shape: {y_pred.shape}, dtype: {y_pred.dtype}")

            # Check shapes match
            if y_test_1d.shape != y_pred.shape:
                self.logger.error(f"Shape mismatch between y_test_1d {y_test_1d.shape} and y_pred {y_pred.shape}")
                # Attempt to reshape y_pred if it looks like probabilities were returned
                if y_pred.ndim == 2:
                    self.logger.warning("y_pred seems to be probabilities, taking argmax")
                    y_pred = np.argmax(y_pred, axis=1).astype(int)
                    if y_test_1d.shape != y_pred.shape:
                        raise ValueError(f"Shape mismatch persists after argmax: y_test_1d {y_test_1d.shape} vs y_pred {y_pred.shape}")
                else:
                    raise ValueError(f"Shape mismatch between y_test_1d and y_pred")
            
            # Get probabilities if available
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)
                # For binary classification, ensure we get the right probability column
                if self.binary_classification and y_pred_proba.shape[1] > 2:
                    self.logger.warning(f"Got {y_pred_proba.shape[1]} probability columns in binary mode, using first vs. rest")
                    # Sum all non-zero class probabilities for binary case
                    y_pred_proba = np.column_stack([y_pred_proba[:, 0], np.sum(y_pred_proba[:, 1:], axis=1)])
            else:
                y_pred_proba = None
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_test_1d, y_pred),
                'balanced_accuracy': balanced_accuracy_score(y_test_1d, y_pred),
                'precision_weighted': precision_score(y_test_1d, y_pred, average='weighted', zero_division=0),
                'recall_weighted': recall_score(y_test_1d, y_pred, average='weighted', zero_division=0),
                'f1_weighted': f1_score(y_test_1d, y_pred, average='weighted', zero_division=0)
            }
            
            # Add ROC AUC if probabilities are available
            if y_pred_proba is not None:
                if self.binary_classification:
                    # Binary case - use column 1 probability (positive class)
                    if y_pred_proba.shape[1] == 2:
                        metrics['roc_auc'] = roc_auc_score(y_test_1d, y_pred_proba[:, 1])
                    else:
                        self.logger.warning(f"Expected 2 columns in predict_proba for binary, got {y_pred_proba.shape[1]}. Skipping ROC AUC.")
                else:
                    # Multi-class case
                    if len(np.unique(y_test_1d)) > 1 and y_pred_proba.shape[1] == len(self.target_cols):
                        metrics['roc_auc_ovr'] = roc_auc_score(y_test_1d, y_pred_proba, multi_class='ovr')
                        metrics['roc_auc_ovo'] = roc_auc_score(y_test_1d, y_pred_proba, multi_class='ovo')
                    else:
                        self.logger.warning(f"Could not calculate multi-class ROC AUC. Unique labels: {len(np.unique(y_test_1d))}, Prob shape: {y_pred_proba.shape}, Expected classes: {len(self.target_cols)}")

            # Add confusion matrix
            metrics['confusion_matrix'] = confusion_matrix(y_test_1d, y_pred)
            
            # Perform cross-validation if training data is provided
            if X_train is not None and y_train is not None:
                # Ensure y_train is 1D for CV
                y_train_1d = self._ensure_1d_target(y_train)
                self.logger.debug(f"y_train_1d shape for CV: {y_train_1d.shape}, dtype: {y_train_1d.dtype}")
                
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
                
                # Define scoring metrics based on classification type
                scoring = ['accuracy', 'balanced_accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
                if self.binary_classification:
                    scoring.append('roc_auc')
                else:
                    # Use roc_auc_ovr for multi-class CV scoring
                    scoring.append('roc_auc_ovr') 
                
                cv_results = cross_validate(
                    model,
                    X_train,
                    y_train_1d,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=self.n_jobs,
                    error_score='raise' # Raise error during CV if scoring fails
                )
                
                # Add CV metrics
                for metric in scoring:
                    test_metric_key = f'test_{metric}'
                    if test_metric_key in cv_results:
                        metrics[f'cv_{metric}_mean'] = cv_results[test_metric_key].mean()
                        metrics[f'cv_{metric}_std'] = cv_results[test_metric_key].std()
                    else:
                        self.logger.warning(f"CV metric {test_metric_key} not found in results.")
            
            # Log metrics with proper formatting
            self.logger.info(f"Evaluation metrics for {model_name}:")
            for metric, value in metrics.items():
                if metric != 'confusion_matrix':
                    if isinstance(value, (int, float)): 
                        self.logger.info(f"  {metric}: {value:.4f}")
                    else:
                        # Handle potential non-numeric types gracefully
                        self.logger.info(f"  {metric}: {str(value)}")
            
            # Log confusion matrix separately
            if 'confusion_matrix' in metrics and isinstance(metrics['confusion_matrix'], np.ndarray):
                self.logger.info("  Confusion Matrix:")
                cm_str = "\n".join(["    " + str(row) for row in metrics['confusion_matrix']])
                self.logger.info(cm_str)
            
            return metrics
        
        except ValueError as ve:
             self.logger.error(f"ValueError during evaluation of {model_name}: {ve}")
             self.logger.error(f"y_test_1d details - shape: {y_test_1d.shape}, dtype: {y_test_1d.dtype}, unique: {np.unique(y_test_1d)}")
             self.logger.error(f"y_pred details - shape: {y_pred.shape}, dtype: {y_pred.dtype}, unique: {np.unique(y_pred)}")
             # Return empty metrics or re-raise
             return {'error': str(ve)}
        except Exception as e:
            self.logger.error(f"Unexpected error during evaluation of {model_name}: {e}")
            self.logger.error(traceback.format_exc())
            # Return empty metrics or re-raise
            return {'error': str(e)}

    def train_model(self, model: Any, X: pd.DataFrame, y: Union[pd.DataFrame, pd.Series, np.ndarray]) -> Any:
        """Train a single model on provided data and return the fitted estimator.

        Handles XGBoost special-casing and one-hot/multi-column targets.
        """
        try:
            self.logger.info(f"Training model of type: {type(model).__name__}")

            # Keep feature names to avoid sklearn warnings
            feature_names = list(X.columns) if hasattr(X, 'columns') else None

            # Special handling for XGBoost estimators
            if hasattr(model, '__class__') and 'XGB' in model.__class__.__name__:
                if isinstance(y, pd.DataFrame) and y.shape[1] > 1:
                    y_fit = np.argmax(y.values, axis=1)
                else:
                    y_fit = y

                model.fit(X, y_fit)

                # Try to set feature_names_in_ when missing
                if feature_names is not None and not hasattr(model, 'feature_names_in_'):
                    try:
                        model.feature_names_in_ = np.array(feature_names)
                    except Exception:
                        self.logger.debug("Could not set feature_names_in_ for XGBoost model")

            else:
                # For scikit-learn style estimators
                if isinstance(y, pd.DataFrame) and y.shape[1] > 1:
                    y_fit = np.argmax(y.values, axis=1)
                    model.fit(X, y_fit)
                else:
                    # Single column DataFrame or Series
                    if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
                        model.fit(X, y.iloc[:, 0])
                    else:
                        model.fit(X, y)

                # Try to set feature_names_in_
                if feature_names is not None and not hasattr(model, 'feature_names_in_'):
                    try:
                        model.feature_names_in_ = np.array(feature_names)
                    except Exception:
                        self.logger.debug(f"Could not set feature_names_in_ for {type(model).__name__}")

            self.logger.info(f"Finished training {type(model).__name__}")
            return model

        except Exception as e:
            self.logger.error(f"Error training model {type(model).__name__}: {e}")
            self.logger.error(traceback.format_exc())
            raise

    def train_models(self, models: List[str], feature_importance_file: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """Train multiple models over configured feature sizes and return results.

        - `models` is a list of model keys present in `self.models`.
        - If `feature_importance_file` is provided, it will be used to pick top features; otherwise `DEFAULT_FEATURE_SET` is used.
        """
        results: Dict[str, Any] = {}

        # Load feature importance ranking if provided
        if feature_importance_file:
            try:
                fi_df = pd.read_csv(feature_importance_file)
                ranked_features = fi_df.sort_values(by=fi_df.columns[1], ascending=False).iloc[:, 0].tolist()
            except Exception as e:
                self.logger.warning(f"Could not load feature importance file {feature_importance_file}: {e}")
                ranked_features = DEFAULT_FEATURE_SET
        else:
            ranked_features = DEFAULT_FEATURE_SET

        # Ensure valid models
        valid_models = [m for m in models if m in self.models]
        if not valid_models:
            self.logger.error("No valid models provided to train_models")
            return results

        # Train each model using available training data
        train_data, test_data, val_data = self.load_data()

        for model_name in valid_models:
            try:
                model_cfg = self.models[model_name]
                self.logger.info(f"Starting training loop for {model_name}")

                # Use top-N features as configured
                top_features = [f for f in ranked_features if f in train_data.columns]
                if not top_features:
                    top_features = [f for f in DEFAULT_FEATURE_SET if f in train_data.columns]

                X_train = train_data[top_features]
                y_train = train_data['less_than_30day'].astype(int) if self.binary_classification and 'less_than_30day' in train_data.columns else train_data[self.target_cols]

                # Instantiate model with base params
                model_instance = model_cfg.model_class(**model_cfg.base_params) if hasattr(model_cfg, 'model_class') else None
                if model_instance is None:
                    self.logger.error(f"Model class not available for {model_name}")
                    continue

                # Train
                trained_model = self.train_model(model_instance, X_train, y_train)

                # Evaluate
                X_test = test_data[top_features]
                y_test = test_data['less_than_30day'].astype(int) if self.binary_classification and 'less_than_30day' in test_data.columns else test_data[self.target_cols]

                metrics = self.evaluate_model(trained_model, X_test, y_test, model_name=model_name, dataset_name=self.dataset, X_train=X_train, y_train=y_train)

                # Save model and results
                self.save_model(trained_model, model_name=model_name, dataset_name=self.dataset, feature_names=top_features, params=self.get_model_params(trained_model), is_best=False)

                results[model_name] = {
                    'model': trained_model,
                    'metrics': metrics,
                    'features': top_features
                }

            except Exception as e:
                self.logger.error(f"Error in training loop for {model_name}: {e}")
                self.logger.error(traceback.format_exc())
                continue

        return results

    def train_final_model(self, model_name: str, feature_names: Optional[List[str]] = None) -> Tuple[Any, Dict[str, Any]]:
        """Train a final model (single) on the full training data and return the fitted model and metrics.

        This is intended to be used after selecting the best configuration.
        """
        try:
            if model_name not in self.models:
                raise ValueError(f"Unknown model requested for final training: {model_name}")

            train_data, test_data, val_data = self.load_data()

            if feature_names is None:
                feature_names = [f for f in DEFAULT_FEATURE_SET if f in train_data.columns]

            X_train = train_data[feature_names]
            y_train = train_data['less_than_30day'].astype(int) if self.binary_classification and 'less_than_30day' in train_data.columns else train_data[self.target_cols]

            model_cfg = self.models[model_name]
            model_instance = model_cfg.model_class(**model_cfg.base_params) if hasattr(model_cfg, 'model_class') else None
            if model_instance is None:
                raise ValueError(f"Model class missing for {model_name}")

            trained_model = self.train_model(model_instance, X_train, y_train)

            # Evaluate on test set
            X_test = test_data[feature_names]
            y_test = test_data['less_than_30day'].astype(int) if self.binary_classification and 'less_than_30day' in test_data.columns else test_data[self.target_cols]

            metrics = self.evaluate_model(trained_model, X_test, y_test, model_name=model_name, dataset_name=self.dataset, X_train=X_train, y_train=y_train)

            # Save as best
            self.save_model(trained_model, model_name=model_name, dataset_name=self.dataset, feature_names=feature_names, params=self.get_model_params(trained_model), is_best=True)

            return trained_model, metrics

        except Exception as e:
            self.logger.error(f"Error training final model {model_name}: {e}")
            self.logger.error(traceback.format_exc())
            raise

    def generate_important_plots(
        self,
        model,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_test: pd.DataFrame,
        model_name: str,
        dataset_name: str
    ) -> None:
        """Generate and save the most important data science plots.
        In fast mode, only essential plots are generated.
        
        Args:
            model: Trained model
            X_train: Training features
            y_train: Training targets
            X_test: Test features
            y_test: Test targets
            model_name: Name of the model
            dataset_name: Name of the dataset
        """
        self.logger.info(f"Generating plots for {model_name} on {dataset_name}")
        
        # Create directory for plots with simplified structure
        plots_dir = self.output_dir / 'plots' / dataset_name / model_name
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # List of plots to generate based on mode
        plots_to_generate = []
        
        if hasattr(self, 'fast_mode') and self.fast_mode:
            # Fast mode: Generate only essential plots (confusion matrix, ROC, precision-recall)
            self.logger.info("Fast mode: Generating only essential plots")
            plots_to_generate = ['confusion_matrix', 'roc_curve', 'precision_recall', 'feature_importance']
        else:
            # Full mode: Generate all plots except SHAP (removed)
            plots_to_generate = [
                'confusion_matrix', 'roc_curve', 'precision_recall', 'feature_importance',
                'ks_plot', 'qq_plot', 'cumulative_variance', 'elbow_curve',
                'silhouette_curve', 'gini_entropy', 'bias_variance'
            ]
        
        try:
            # Convert multi-class targets to class indices if needed for plotting
            # This ensures consistent format for all plots
            y_test_1d = self._ensure_1d_target(y_test)
            
            # Get predictions in the right format
            try:
                y_pred = model.predict(X_test)
                
                # Ensure predictions are 1D for consistent plotting
                if hasattr(y_pred, 'shape') and y_pred.ndim > 1:
                    self.logger.debug(f"Converting multi-dimensional predictions (shape {y_pred.shape}) to 1D for plotting")
                    y_pred = np.argmax(y_pred, axis=1) if y_pred.shape[1] > 1 else y_pred.flatten()
                
                # If using XGBoost with binary_classification, ensure predicted values match expected format
                if model_name == 'xgboost' and self.binary_classification:
                    self.logger.debug(f"XGBoost binary classification: y_pred shape={y_pred.shape if hasattr(y_pred, 'shape') else 'no shape'}")
                    self.logger.debug(f"y_test_1d shape={y_test_1d.shape if hasattr(y_test_1d, 'shape') else 'no shape'}")
                    
                    # Ensure formats match to avoid the "mix of binary and multilabel-indicator targets" error
                    if np.array_equal(np.unique(y_pred), np.array([0, 1, 2])) and np.array_equal(np.unique(y_test_1d), np.array([0, 1])):
                        # Convert multi-class predictions to binary (common XGBoost issue)
                        self.logger.warning("Converting multi-class predictions to binary format for consistent evaluation")
                        y_pred = (y_pred > 0).astype(int)  # Any non-zero class is treated as positive class
            except Exception as pred_error:
                self.logger.error(f"Error getting predictions for plots: {pred_error}")
                self.logger.error(traceback.format_exc())
                return
            
            # Essential plot: Confusion Matrix (always generate)
            if 'confusion_matrix' in plots_to_generate:
                try:
                    # Plot confusion matrix
                    plt.figure(figsize=(8, 6))  # Smaller figure size for faster rendering
                    cm = confusion_matrix(y_test_1d, y_pred)
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
                    plt.xlabel('Predicted')
                    plt.ylabel('True')
                    plt.title(f'Confusion Matrix - {model_name}')
                    plt.tight_layout()
                    plt.savefig(plots_dir / 'confusion_matrix.png', dpi=100)  # Remove number prefix
                    plt.close()
                    self.logger.info("Generated confusion matrix")
                except Exception as cm_error:
                    self.logger.error(f"Error generating confusion matrix: {cm_error}")
            
            # Get probability predictions if available
            y_pred_proba = None
            if hasattr(model, 'predict_proba'):
                try:
                    y_pred_proba = model.predict_proba(X_test)
                    
                    # Handle binary classification with XGBoost that returns 3-class probabilities
                    if self.binary_classification and y_pred_proba.shape[1] > 2:
                        self.logger.warning(f"XGBoost returning {y_pred_proba.shape[1]} probability columns in binary mode. Converting to binary format.")
                        # Combine all non-zero class probabilities into a single positive class
                        y_pred_proba = np.column_stack([y_pred_proba[:, 0], np.sum(y_pred_proba[:, 1:], axis=1)])
                except Exception as proba_error:
                    self.logger.error(f"Error getting probability predictions: {proba_error}")
                    self.logger.debug(traceback.format_exc())
                    y_pred_proba = None
            
            # ROC Curve (essential)
            if 'roc_curve' in plots_to_generate and y_pred_proba is not None:
                try:
                    plt.figure(figsize=(8, 6))  # Smaller figure size
                    
                    from sklearn.metrics import roc_curve, auc
                    
                    # For multi-class, calculate simplified ROC curve
                    if not self.binary_classification and y_pred_proba.shape[1] > 2:
                        # In fast mode, only plot for first class
                        n_classes = 1 if hasattr(self, 'fast_mode') and self.fast_mode else y_pred_proba.shape[1]
                        fpr = dict()
                        tpr = dict()
                        roc_auc = dict()
                        
                        # Compute ROC curve and ROC area for each class (limited)
                        for i in range(n_classes):
                            fpr[i], tpr[i], _ = roc_curve((y_test_1d == i).astype(int), y_pred_proba[:, i])
                            roc_auc[i] = auc(fpr[i], tpr[i])
                            plt.plot(fpr[i], tpr[i], lw=2,
                                    label=f'Class {i} (AUC = {roc_auc[i]:.2f})')
                    else:
                        # Binary case
                        if hasattr(y_test, 'values'):
                            y_true = y_test.values
                        else:
                            y_true = y_test
                            
                        # For binary classification, use the second column (positive class probability)
                        if y_pred_proba.shape[1] == 2:
                            y_pred_proba_binary = y_pred_proba[:, 1]
                        else:
                            y_pred_proba_binary = y_pred_proba  # If somehow it's a 1D array already
                            
                        fpr, tpr, _ = roc_curve(y_test_1d, y_pred_proba_binary)
                        roc_auc = auc(fpr, tpr)
                        
                        plt.plot(fpr, tpr, lw=2, 
                                label=f'ROC curve (AUC = {roc_auc:.2f})')
                    
                    plt.plot([0, 1], [0, 1], 'k--', lw=1)
                    plt.xlim([0.0, 1.0])
                    plt.ylim([0.0, 1.05])
                    plt.xlabel('False Positive Rate')
                    plt.ylabel('True Positive Rate')
                    plt.title('ROC Curve')
                    plt.legend(loc="lower right")
                    plt.tight_layout()
                    plt.savefig(plots_dir / 'roc_curve.png', dpi=100)  # Remove number prefix
                    plt.close()
                    self.logger.info("Generated ROC curve")
                except Exception as roc_error:
                    self.logger.error(f"Error generating ROC curve: {roc_error}")
                    self.logger.debug(traceback.format_exc())
            
            # Precision-Recall Curve (essential)
            if 'precision_recall' in plots_to_generate and y_pred_proba is not None:
                try:
                    plt.figure(figsize=(8, 6))  # Smaller figure
                    
                    from sklearn.metrics import precision_recall_curve, average_precision_score
                    
                    # Handle multi-class vs binary
                    if not self.binary_classification and y_pred_proba.shape[1] > 2:
                        # In fast mode, only plot for first class
                        n_classes = 1 if hasattr(self, 'fast_mode') and self.fast_mode else y_pred_proba.shape[1]
                        precision = dict()
                        recall = dict()
                        avg_precision = dict()
                        
                        # Compute PR curve for limited classes
                        for i in range(n_classes):
                            precision[i], recall[i], _ = precision_recall_curve(
                                (y_test_1d == i).astype(int), y_pred_proba[:, i])
                            avg_precision[i] = average_precision_score(
                                (y_test_1d == i).astype(int), y_pred_proba[:, i])
                            plt.plot(recall[i], precision[i], lw=2,
                                    label=f'Class {i} (AP = {avg_precision[i]:.2f})')
                    else:
                        # Binary case
                        # For binary classification, use the second column (positive class probability)
                        if y_pred_proba.shape[1] == 2:
                            y_pred_proba_binary = y_pred_proba[:, 1]
                        else:
                            y_pred_proba_binary = y_pred_proba  # If somehow it's a 1D array already
                            
                        precision, recall, _ = precision_recall_curve(y_test_1d, y_pred_proba_binary)
                        ap_score = average_precision_score(y_test_1d, y_pred_proba_binary)
                        
                        plt.plot(recall, precision, lw=2,
                                label=f'AP = {ap_score:.2f}')
                    
                    plt.xlim([0.0, 1.0])
                    plt.ylim([0.0, 1.05])
                    plt.xlabel('Recall')
                    plt.ylabel('Precision')
                    plt.title('Precision-Recall Curve')
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(plots_dir / 'precision_recall_curve.png', dpi=100)  # Remove number prefix
                    plt.close()
                    self.logger.info("Generated Precision-Recall curve")
                except Exception as pr_error:
                    self.logger.error(f"Error generating Precision-Recall curve: {pr_error}")
                    self.logger.debug(traceback.format_exc())
            
            # Feature Importance Plot (more efficient than SHAP)
            if 'feature_importance' in plots_to_generate:
                # Only for models that support feature importance
                if hasattr(model, 'feature_importances_'):
                    plt.figure(figsize=(10, 6))
                    
                    # Get feature importance
                    feature_importance = model.feature_importances_
                    # Sort features by importance
                    indices = np.argsort(feature_importance)[::-1]
                    
                    # Limit to top 20 features for readability
                    n_features = min(20, len(feature_importance))
                    plt.barh(range(n_features), feature_importance[indices[:n_features]])
                    plt.yticks(range(n_features), [X_train.columns[i] for i in indices[:n_features]])
                    plt.xlabel('Feature Importance')
                    plt.title('Feature Importance (MDI)')
                    plt.tight_layout()
                    plt.savefig(plots_dir / 'feature_importance.png', dpi=100)  # Remove number prefix
                    plt.close()
                    self.logger.info("Generated feature importance plot")
                elif hasattr(model, 'coef_'):
                    # For linear models
                    plt.figure(figsize=(10, 6))
                    
                    # Get coefficients (absolute value for importance)
                    coefs = model.coef_
                    if coefs.ndim > 1:
                        # For multi-class, use mean absolute value across classes
                        feature_importance = np.mean(np.abs(coefs), axis=0)
                    else:
                        feature_importance = np.abs(coefs)
                    
                    # Sort features by importance
                    indices = np.argsort(feature_importance)[::-1]
                    
                    # Limit to top 20 features for readability
                    n_features = min(20, len(feature_importance))
                    plt.barh(range(n_features), feature_importance[indices[:n_features]])
                    plt.yticks(range(n_features), [X_train.columns[i] for i in indices[:n_features]])
                    plt.xlabel('Coefficient Magnitude')
                    plt.title('Feature Importance (Coefficients)')
                    plt.tight_layout()
                    plt.savefig(plots_dir / 'feature_importance.png', dpi=100)  # Remove number prefix
                    plt.close()
                    self.logger.info("Generated coefficient importance plot")
            
            # Skip remaining plots in fast mode
            if hasattr(self, 'fast_mode') and self.fast_mode:
                self.logger.info("Skipping remaining plots in fast mode")
                
                # Create a plot summary even in fast mode
                plot_summary = {
                    "model_name": model_name,
                    "dataset_name": dataset_name,
                    "fast_mode": True,
                    "plots_generated": [
                        "confusion_matrix.png",
                        "roc_curve.png",
                        "precision_recall_curve.png",
                        "feature_importance.png"
                    ],
                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                
                # Save summary to JSON
                with open(plots_dir / 'plot_summary.json', 'w') as f:
                    json.dump(plot_summary, f, indent=4)
                    
                self.logger.info(f"Generated essential plots for {model_name} in fast mode")
                return
            
            # Additional plots only in full mode
            
            # KS Plot (Kolmogorov-Smirnov)
            if 'ks_plot' in plots_to_generate and hasattr(model, 'predict_proba'):
                plt.figure(figsize=(8, 6))
                
                # Get predictions for positive and negative classes
                if isinstance(y_test, pd.DataFrame) and y_test.shape[1] > 1:
                    y_test_indices = np.argmax(y_test.values, axis=1)
                    
                    # Choose first class for KS plot
                    class_idx = 0
                    y_pred_proba = model.predict_proba(X_test)[:, class_idx]
                    y_true = (y_test_indices == class_idx).astype(int)
                else:
                    # Binary case
                    if hasattr(y_test, 'values'):
                        y_true = y_test.values
                    else:
                        y_true = y_test
                        
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # Get positive and negative scores
                pos_scores = y_pred_proba[y_true == 1]
                neg_scores = y_pred_proba[y_true == 0]
                
                # Calculate and plot the CDFs - use fewer points for faster computation
                x_values = np.linspace(0, 1, 100)  # Reduced from 1000
                
                pos_cdf = np.array([np.sum(pos_scores <= x) / len(pos_scores) for x in x_values])
                neg_cdf = np.array([np.sum(neg_scores <= x) / len(neg_scores) for x in x_values])
                
                # KS statistic is the maximum difference between the CDFs
                ks_stat = np.max(np.abs(pos_cdf - neg_cdf))
                ks_x = x_values[np.argmax(np.abs(pos_cdf - neg_cdf))]
                
                plt.plot(x_values, pos_cdf, label='Positive Class')
                plt.plot(x_values, neg_cdf, label='Negative Class')
                plt.axvline(x=ks_x, linestyle='--', 
                           label=f'KS = {ks_stat:.3f} at x={ks_x:.3f}')
                
                plt.xlabel('Predicted Probability')
                plt.ylabel('Cumulative Probability')
                plt.title('Kolmogorov-Smirnov (KS) Plot')
                plt.legend()
                plt.tight_layout()
                plt.savefig(plots_dir / 'ks_plot.png', dpi=100)  # Remove number prefix
                plt.close()
                self.logger.info("Generated KS Plot")
            
            # QQ Plot - simplified
            if 'qq_plot' in plots_to_generate:
                plt.figure(figsize=(8, 6))
                
                from scipy import stats
                
                # Get model predictions and transform to normally distributed if needed
                if hasattr(model, 'predict'):
                    predictions = model.predict(X_test)
                    # For binary classification, probabilities might be better
                    if hasattr(model, 'predict_proba') and len(np.unique(predictions)) < 3:
                        predictions = model.predict_proba(X_test)[:, 1]
                    
                    # Create QQ plot
                    stats.probplot(predictions, dist="norm", plot=plt)
                    plt.title('QQ Plot of Model Predictions')
                    plt.tight_layout()
                    plt.savefig(plots_dir / 'qq_plot.png', dpi=100)  # Remove number prefix
                    plt.close()
                    self.logger.info("Generated QQ Plot")
            
            # Cumulative Explained Variance - on sampled data for speed
            if 'cumulative_variance' in plots_to_generate:
                plt.figure(figsize=(8, 6))
                
                # Sample data for PCA to reduce computation time
                sample_size = min(500, len(X_train))
                sample_indices = np.random.choice(len(X_train), sample_size, replace=False)
                X_sample = X_train.iloc[sample_indices]
                
                # Convert to numpy array for PCA
                X_array = X_sample.values
                
                # Fit PCA and get explained variance ratio
                pca = PCA().fit(X_array)
                explained_variance = pca.explained_variance_ratio_
                cumulative_variance = np.cumsum(explained_variance)
                
                plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o')
                plt.axhline(y=0.95, color='r', linestyle='--', label='95% Explained Variance')
                plt.xlabel('Number of Components')
                plt.ylabel('Cumulative Explained Variance')
                plt.title('Cumulative Explained Variance')
                plt.legend()
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(plots_dir / 'cumulative_variance.png', dpi=100)  # Remove number prefix
                plt.close()
                self.logger.info("Generated Cumulative Explained Variance Plot")
            
            # Elbow Curve for K-Means - simplified with fewer clusters
            if 'elbow_curve' in plots_to_generate:
                plt.figure(figsize=(8, 6))
                
                # Use a sample for clustering to improve performance
                sample_size = min(500, len(X_train))
                sample_indices = np.random.choice(len(X_train), sample_size, replace=False)
                X_sample = X_train.iloc[sample_indices]
                
                # Reduce dimensionality if needed
                if X_sample.shape[1] > 5:  # Lower threshold
                    pca = PCA(n_components=5).fit(X_sample)  # Fewer components
                    X_reduced = pca.transform(X_sample)
                    self.logger.info(f"Reduced dimensionality from {X_sample.shape[1]} to 5 features for clustering")
                else:
                    X_reduced = X_sample.values
                
                # Calculate K-means with fewer K values
                inertia = []
                k_range = range(1, min(6, len(X_sample) // 10 + 1))  # Reduced range
                for k in k_range:
                    kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=2)  # Reduce n_init for speed
                    kmeans.fit(X_reduced)
                    inertia.append(kmeans.inertia_)
                
                plt.plot(k_range, inertia, marker='o')
                plt.xlabel('Number of Clusters (k)')
                plt.ylabel('Inertia')
                plt.title('Elbow Curve for K-means Clustering')
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(plots_dir / 'elbow_curve.png', dpi=100)  # Remove number prefix
                plt.close()
                self.logger.info("Generated Elbow Curve")
            
            # Summary information about generated plots
            plot_summary = {
                "model_name": model_name,
                "dataset_name": dataset_name,
                "plots_generated": [
                    "confusion_matrix.png",
                    "roc_curve.png",
                    "precision_recall_curve.png",
                    "feature_importance.png",
                    "ks_plot.png",
                    "qq_plot.png",
                    "cumulative_variance.png",
                    "elbow_curve.png"
                ],
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            # Save summary to JSON
            with open(plots_dir / 'plot_summary.json', 'w') as f:
                json.dump(plot_summary, f, indent=4)
                
            self.logger.info(f"Generated plots for {model_name}")
            
        except Exception as e:
            self.logger.error(f"Error generating plots: {str(e)}")
            self.logger.error(traceback.format_exc())

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load and prepare the training, test, and validation data.
        
        Returns:
            Tuple of (train_data, test_data, val_data) DataFrames
        """
        try:
            self.logger.info(f"Loading data from {self.data_dir}/{self.dataset}/...")
            
            # Identify dataset files - using correct naming convention
            # Assuming feature_pipeline saves splits to a subdirectory named after the dataset
            dataset_dir = self.data_dir / self.dataset 
            # Look for scaled data if scaling was performed in feature_pipeline
            # Assuming scaled files might be named like train_scaled.csv or just train.csv if overwritten
            # Prioritize potentially scaled files if they exist
            training_file = dataset_dir / "train_scaled.csv"
            test_file = dataset_dir / "test_scaled.csv"
            val_file = dataset_dir / "validation_scaled.csv"
            
            if not training_file.exists():
                training_file = dataset_dir / "train.csv"
            if not test_file.exists():
                test_file = dataset_dir / "test.csv"
            if not val_file.exists():
                val_file = dataset_dir / "validation.csv"

            self.logger.info(f"Looking for training file at: {training_file}")
            self.logger.info(f"Looking for test file at: {test_file}")
            self.logger.info(f"Looking for validation file at: {val_file}")
            
            # Check if files exist, otherwise try legacy path format
            if not training_file.exists() or not test_file.exists() or not val_file.exists():
                self.logger.warning("Files not found at standard locations, trying legacy path format...")
                # Check for scaled legacy names first
                training_file_legacy_scaled = self.data_dir / f"{self.dataset}_train_scaled.csv"
                test_file_legacy_scaled = self.data_dir / f"{self.dataset}_test_scaled.csv"
                val_file_legacy_scaled = self.data_dir / f"{self.dataset}_validation_scaled.csv"
                
                if training_file_legacy_scaled.exists():
                    training_file = training_file_legacy_scaled
                else:
                    training_file = self.data_dir / f"{self.dataset}_train.csv"
                if test_file_legacy_scaled.exists():
                    test_file = test_file_legacy_scaled
                else:
                    test_file = self.data_dir / f"{self.dataset}_test.csv"
                if val_file_legacy_scaled.exists():
                    val_file = val_file_legacy_scaled
                else:
                    val_file = self.data_dir / f"{self.dataset}_validation.csv"
                
                self.logger.info(f"Trying legacy training file at: {training_file}")
                self.logger.info(f"Trying legacy test file at: {test_file}")
                self.logger.info(f"Trying legacy validation file at: {val_file}")
            
            if not training_file.exists():
                self.logger.error(f"Training file not found: {training_file}")
                raise FileNotFoundError(f"Training file not found: {training_file}")
                
            if not test_file.exists():
                self.logger.error(f"Test file not found: {test_file}")
                raise FileNotFoundError(f"Test file not found: {test_file}")
                
            if not val_file.exists():
                self.logger.error(f"Validation file not found: {val_file}")
                raise FileNotFoundError(f"Validation file not found: {val_file}")
            
            # Load datasets
            train_data = pd.read_csv(training_file)
            test_data = pd.read_csv(test_file)
            val_data = pd.read_csv(val_file)
            
            self.logger.info(f"Loaded training data with {len(train_data)} rows from {training_file}")
            self.logger.info(f"Loaded test data with {len(test_data)} rows from {test_file}")
            self.logger.info(f"Loaded validation data with {len(val_data)} rows from {val_file}")
            
            # Sample data for faster training if enabled
            if self.use_sample:
                original_train_size = len(train_data)
                original_test_size = len(test_data)
                original_val_size = len(val_data)
                
                # Set replace=True when sample_frac > 1 to allow upsampling
                replace = self.sample_frac > 1
                
                train_data = train_data.sample(
                    frac=self.sample_frac, 
                    random_state=self.random_state,
                    replace=replace
                )
                test_data = test_data.sample(
                    frac=self.sample_frac, 
                    random_state=self.random_state,
                    replace=replace
                )
                val_data = val_data.sample(
                    frac=self.sample_frac, 
                    random_state=self.random_state,
                    replace=replace
                )
                
                self.logger.info(f"Sampled training data: {len(train_data)} rows (from {original_train_size})")
                self.logger.info(f"Sampled test data: {len(test_data)} rows (from {original_test_size})")
                self.logger.info(f"Sampled validation data: {len(val_data)} rows (from {original_val_size})")
            
            # Store the raw data for use in feature importance and other functions
            self.train_data = train_data.copy()
            self.test_data = test_data.copy()
            self.val_data = val_data.copy()
                
            return train_data, test_data, val_data
            
        except Exception as e:
            self.logger.error(f"Error loading data: {str(e)}")
            raise

    def get_model_params(self, model: Any) -> Dict[str, Any]:
        """Get and format model parameters for serialization.
        
        Args:
            model: The model object
            
        Returns:
            Dictionary of model parameters
        """
        params = {}
        
        # Try to get parameters from different model types
        if hasattr(model, 'get_params'):
            # Most scikit-learn models
            params = model.get_params()
        elif hasattr(model, 'estimator') and hasattr(model.estimator, 'get_params'):
            # Handle CalibratedClassifierCV and other meta-estimators
            params = {'estimator_params': model.estimator.get_params()}
        elif hasattr(model, '_Booster') and hasattr(model._Booster, 'save_config'):
            # XGBoost models
            try:
                import json
                config = model._Booster.save_config()
                params = json.loads(config)
            except Exception as e:
                self.logger.warning(f"Could not extract XGBoost parameters: {e}")
                params = {'xgboost_error': str(e)}
                
        # Convert numpy values and other non-serializable types
        def convert_param(param):
            if isinstance(param, np.ndarray):
                return param.tolist()
            elif isinstance(param, np.number):
                return float(param)
            elif hasattr(param, '__call__'):
                return param.__name__ if hasattr(param, '__name__') else str(param)
            elif isinstance(param, (pd.DataFrame, pd.Series)):
                return f"<pandas object: {type(param).__name__}>"
            else:
                return param
                
        # Clean parameters for serialization
        cleaned_params = {}
        for k, v in params.items():
            if isinstance(v, dict):
                cleaned_params[k] = {sk: convert_param(sv) for sk, sv in v.items()}
            else:
                cleaned_params[k] = convert_param(v)
                
        return cleaned_params
    
    def _ensure_1d_target(self, y: Union[pd.DataFrame, pd.Series, np.ndarray]) -> np.ndarray:
        """Convert multi-class targets from one-hot encoding to class indices if needed.
        
        Args:
            y: Target data (DataFrame, Series, or ndarray)
            
        Returns:
            1D array of class indices or original array if already 1D and numeric
        """
        self.logger.debug(f"Ensuring 1D target. Input type: {type(y)}, shape: {getattr(y, 'shape', 'N/A')}")
        
        if isinstance(y, pd.DataFrame):
            if y.shape[1] > 1:
                # Likely one-hot encoded multi-class
                self.logger.debug(f"Converting DataFrame (shape {y.shape}) to 1D class indices using argmax.")
                return np.argmax(y.values, axis=1)
            elif y.shape[1] == 1:
                # DataFrame with a single column
                self.logger.debug("Converting single-column DataFrame to 1D ndarray.")
                # Ensure it's numeric before returning values
                try:
                    return y.iloc[:, 0].astype(int).values
                except ValueError:
                     self.logger.error("Single column DataFrame target could not be converted to int.")
                     raise
            else:
                # Empty DataFrame
                return np.array([])
        elif isinstance(y, pd.Series):
            self.logger.debug("Converting Series to 1D ndarray.")
            # Ensure it's numeric
            try:
                return y.astype(int).values
            except ValueError:
                self.logger.error("Series target could not be converted to int.")
                raise
        elif isinstance(y, np.ndarray):
            if y.ndim > 1:
                if y.shape[1] > 1:
                    # Likely one-hot encoded multi-class ndarray
                    self.logger.debug(f"Converting ndarray (shape {y.shape}) to 1D class indices using argmax.")
                    return np.argmax(y, axis=1)
                elif y.shape[1] == 1:
                    # ndarray with a single column
                    self.logger.debug("Flattening single-column ndarray.")
                    return y.flatten().astype(int)
                else:
                     # Empty ndarray
                    return np.array([])
            else:
                 # Already 1D ndarray
                return y.astype(int)
        else:
             # Handle other potential types (e.g., lists)
            try:
                return np.array(y).astype(int)
            except (TypeError, ValueError) as e:
                self.logger.error(f"Could not convert target of type {type(y)} to 1D int array: {e}")
                raise

    def save_model(
        self,
        model,
        model_name: str,
        dataset_name: str,
        feature_names: List[str],
        params: Dict[str, Any],
        is_best: bool = False
    ) -> None:
        """Save a trained model to disk.
        
        Args:
            model: Trained model to save
            model_name: Name of the model
            dataset_name: Name of the dataset
            feature_names: List of feature names used
            params: Model parameters
            is_best: Whether this is the best model
        """
        try:
            # Create model directory
            model_dir = self.model_dir / dataset_name
            model_dir.mkdir(parents=True, exist_ok=True)
            
            # Calibrate the model if SMOTE was used during training
            if self.use_smote and hasattr(model, 'predict_proba'):
                self.logger.info(f"Calibrating model probabilities to adjust for SMOTE sampling")
                # Try to load test data for calibration
                test_path = self.data_dir / self.dataset / 'test.csv'
                if test_path.exists():
                    test_data = pd.read_csv(test_path)
                    if all(feat in test_data.columns for feat in feature_names):
                        # Use a small subset of test data for calibration
                        X_calib = test_data[feature_names].sample(min(1000, len(test_data)))
                        if 'less_than_30day' in test_data.columns:
                            y_calib = test_data.loc[X_calib.index, 'less_than_30day'].astype(int)
                            
                            # Create and fit a calibrated classifier
                            calibrated_model = CalibratedClassifierCV(
                                model, cv='prefit', method='sigmoid'
                            )
                            calibrated_model.fit(X_calib, y_calib)
                            self.logger.info(f"Model calibrated using {len(X_calib)} samples")
                            
                            # Use the calibrated model
                            model = calibrated_model
            
            if is_best:
                # Save best model in root model directory with standard name
                model_path = self.model_dir / f"best_{dataset_name}_model.joblib"
                metadata_path = self.model_dir / f"best_{dataset_name}_model_metadata.json"
                preproc_path = self.model_dir / f"best_{dataset_name}_preprocessing_config.json"
            else:
                # Save regular model in dataset subdirectory
                model_path = model_dir / f"{model_name}.joblib"
                metadata_path = model_dir / f"{model_name}_metadata.json"
                preproc_path = model_dir / f"{model_name}_preprocessing_config.json"
            
            # Save model
            joblib.dump(model, model_path)
            
            # Save metadata
            metadata = {
                'model_name': model_name,
                'dataset_name': dataset_name,
                'feature_names': feature_names,
                'params': params,
                'timestamp': datetime.datetime.now().isoformat(),
                'is_best': is_best,
                'calibrated': self.use_smote and hasattr(model, 'predict_proba')
            }
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # Save preprocessing configuration
            preprocessing_config = {
                'feature_names': feature_names,
                'n_features': len(feature_names),
                'target_columns': TARGET_COLS,
                'scaler_type': 'StandardScaler' if hasattr(self, 'scaler') else None,
                'encoders': {name: encoder.__class__.__name__ 
                           for name, encoder in self.encoders.items()} if hasattr(self, 'encoders') else {},
                'feature_importance': self.feature_importance.to_dict('records') if hasattr(self, 'feature_importance') else None
            }
            
            with open(preproc_path, 'w') as f:
                json.dump(preprocessing_config, f, indent=2)
            
            self.logger.info(f"Saved {model_name} model to {model_path}")
            self.logger.info(f"Saved {model_name} metadata to {metadata_path}")
            self.logger.info(f"Saved {model_name} preprocessing config to {preproc_path}")
            
        except Exception as e:
            self.logger.error(f"Error saving model {model_name}: {e}")
            self.logger.error(traceback.format_exc())

    def plot_results(self, model_results: ModelResults, prefix: str = "") -> None:
        """Plot model evaluation results.
        
        Args:
            model_results: Model results dictionary
            prefix: Prefix for saved files
        """
        try:
            # Create output directory
            plots_dir = self.output_dir / 'plots' / self.dataset
            plots_dir.mkdir(parents=True, exist_ok=True)
            
            # Extract metrics
            metrics = model_results.get('metrics', {})
            model_name = model_results.get('model_name', 'unknown')
            
            # Plot confusion matrix
            if 'confusion_matrix' in metrics:
                plt.figure(figsize=(10, 8))
                cm = metrics['confusion_matrix']
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
                plt.xlabel('Predicted')
                plt.ylabel('True')
                plt.title(f'Confusion Matrix - {model_name}')
                plt.savefig(plots_dir / f'{prefix}confusion_matrix.png')
                plt.close()
                
            # Log plot creation
            self.logger.info(f"Plotted results for {model_name}")
            
        except Exception as e:
            self.logger.error(f"Error plotting results: {e}")
            self.logger.error(traceback.format_exc())

def main() -> int:
    """Main function to orchestrate the pipeline."""
    parser = argparse.ArgumentParser(
        description='MediWatch: Train ML models for diabetic readmission prediction',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter  # Show defaults in help
    )
    
    # Data source options
    data_group = parser.add_argument_group('Data Options')
    data_group.add_argument('--data-dir', type=str, default=FEATURES_DIR,
                      help='Directory containing processed feature data')
    data_group.add_argument('--output-dir', type=str, default=Path(TRAINING_DIR) / "models",
                      help='Directory to save trained models and results')
    data_group.add_argument('--dataset', type=str, default='dia_eng_data',
                      help='Dataset name to use for training (dia_eng_data, syn_eng_data, etc.)')
    data_group.add_argument('--sample', action='store_true', 
                      help='Use a sample of the data for faster training')
    data_group.add_argument('--sample-frac', type=float, default=0.3,
                      help='Fraction of data to sample if --sample is used')
    
    # Model selection options
    model_group = parser.add_argument_group('Model Selection and Training')
    model_group.add_argument('--models', nargs='+', type=str, 
                      default=['logistic_regression', 'random_forest', 'gradient_boosting',
                              'decision_tree', 'extra_trees', 'xgboost'],
                      help='Models to train (space-separated list). Available options: '
                           'logistic_regression, knn, random_forest, gradient_boosting, '
                           'decision_tree, extra_trees, xgboost')
    model_group.add_argument('--n-features', type=int, default=7,
                      help='Number of top features to use for training')
    model_group.add_argument('--binary-classification', '-bc', action='store_true', 
                      help='Use binary classification instead of three-class classification')
    
    # Hyperparameter optimization options
    hpo_group = parser.add_argument_group('Hyperparameter Optimization')
    hpo_group.add_argument('--n-trials', type=int, default=50,
                      help='Number of hyperparameter optimization trials per model')
    hpo_group.add_argument('--timeout', type=int, default=600,
                      help='Maximum time in seconds for hyperparameter optimization per model')
    hpo_group.add_argument('--fast', action='store_true', 
                      help='Run in fast mode with fewer trials and simplified plots')
    
    # Class imbalance handling options
    imbalance_group = parser.add_argument_group('Class Imbalance Handling')
    imbalance_group.add_argument('--use-smote', action='store_true', 
                      help='Use SMOTE to handle class imbalance by generating synthetic samples')
    imbalance_group.add_argument('--smote-strategy', type=str, default='auto',
                      help='SMOTE sampling strategy: "auto", "minority", or a float ratio')
    
    # Execution options
    exec_group = parser.add_argument_group('Execution Options')
    exec_group.add_argument('--seed', type=int, default=77, 
                      help='Random seed for reproducibility')
    exec_group.add_argument('--n-jobs', type=int, default=-1,
                      help='Number of parallel jobs (-1 for all cores)')
    
    # MLflow tracking options
    mlflow_group = parser.add_argument_group('MLflow Experiment Tracking')
    mlflow_group.add_argument('--mlflow-uri', type=str, default=None,
                      help='MLflow tracking URI (default: file-based in output directory)')
    mlflow_group.add_argument('--experiment-name', type=str, default='diabetic_readmission_experiment',
                      help='MLflow experiment name for tracking results')
    
    args = parser.parse_args()
    
    # Configure logging - avoid duplicate handlers
    root_logger = logging.getLogger()
    if root_logger.handlers:
        root_logger.handlers.clear()
        
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # Create a separate logger for main to avoid duplicate messages
    logger = logging.getLogger(f"{__name__}.main")
    logger.propagate = False
    
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        logger.addHandler(handler)
    
    logger.info(f"Starting training pipeline with args: {args}")
    
    try:
        # Initialize the model trainer
        model_trainer = ModelTrainer(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            random_state=args.seed,
            dataset=args.dataset,
            use_sample=args.sample,
            sample_frac=args.sample_frac,
            n_jobs=args.n_jobs,
            n_features=args.n_features,
            n_trials=args.n_trials,
            timeout=args.timeout,
            mlflow_tracking_uri=args.mlflow_uri,
            experiment_name=args.experiment_name,
            fast_mode=args.fast,
            binary_classification=args.binary_classification,
            use_smote=args.use_smote,
            smote_sampling_strategy=args.smote_strategy
        )
        
        # Run the models
        model_trainer.run_models(args.models)
        
        return 0
        
    except Exception as e:
        logger.error(f"Error in training pipeline: {e}")
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    sys.exit(main())