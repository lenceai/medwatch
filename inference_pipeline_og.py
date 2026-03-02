#!/usr/bin/env python3
"""
Inference Pipeline for Diabetic Readmission Prediction

This module handles model inference and evaluation for the diabetic readmission prediction system.
It loads trained models and runs predictions on new data, with support for both binary and multi-class classification.
"""

import os
import sys
import json
import logging
import argparse
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Tuple
from constants import INFERENCE_DIR, LOGS_DIR, TRAINING_DIR

# Configure logging to suppress ZenML's detailed output
try:
    from constants import configure_zenml_logging
    configure_zenml_logging()
except ImportError:
    # Fallback if constants module is not available
    class ZenMLFilter(logging.Filter):
        def filter(self, record):
            # Filter out verbose ZenML pipeline execution details
            if any(term in str(record.getMessage()) for term in ["artifact", "pipeline_run", "UUID", "orchestrator", "resources=", "metadata="]):
                return False
            return True
    
    # Apply filter to root logger to handle ZenML's output
    root_logger = logging.getLogger()
    root_logger.addFilter(ZenMLFilter())
    logging.getLogger('zenml').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)

import pandas as pd
try:
    import numpy as np
except ImportError:
    # Allow numpy import to fail but still provide basic functionality
    # If needed, define a minimal compatibility layer
    class NumpyStub:
        ndarray = object
    np = NumpyStub()

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, confusion_matrix
)

try:
    import joblib
except ImportError:
    # Define a minimal joblib for basic functionality
    class JoblibStub:
        @staticmethod
        def load(path):
            raise ImportError("Joblib not available, cannot load model")
    joblib = JoblibStub()

try:
    import mlflow
except ImportError:
    # Define a minimal mlflow for basic functionality
    class MlflowStub:
        def set_tracking_uri(self, *args, **kwargs): pass
        def set_experiment(self, *args, **kwargs): pass
        def get_tracking_uri(self): return "stub://not-available"
    mlflow = MlflowStub()

# Default target columns for different classification modes
TARGET_COLS_MULTI = ['less_than_30day', 'more_than_30day', 'not_readmitted']
TARGET_COLS_BINARY = ['less_than_30day', 'not_readmitted']

class InferencePipeline:
    """Handles model inference and evaluation for diabetic readmission prediction."""
    
    def __init__(
        self,
        model_dir: Union[str, Path] = 'output/training/models',
        output_dir: Union[str, Path] = 'output/inference',
        dataset: str = 'dia_eng_data',
        model_dataset: Optional[str] = None,
        binary_classification: bool = False,
        weight_classes: bool = False
    ):
        """Initialize the inference pipeline.
        
        Args:
            model_dir: Directory containing trained models
            output_dir: Directory to save inference results
            dataset: Name of the dataset to use
            model_dataset: Name of the dataset used for the model (if different from dataset)
            binary_classification: Whether to use binary classification
            weight_classes: Whether to use class weighting
        """
        self.model_dir = Path(model_dir)
        self.output_dir = Path(output_dir)
        self.dataset = dataset
        self.model_dataset = model_dataset if model_dataset is not None else dataset
        self.binary_classification = binary_classification
        self.weight_classes = weight_classes
        self.target_cols = TARGET_COLS_BINARY if binary_classification else TARGET_COLS_MULTI
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.logger = self._setup_logger()
        
        # Log initialization parameters
        self.logger.info(f"Initialized InferencePipeline with:")
        self.logger.info(f"  Model directory: {self.model_dir}")
        self.logger.info(f"  Output directory: {self.output_dir}")
        self.logger.info(f"  Dataset: {self.dataset}")
        self.logger.info(f"  Model dataset: {self.model_dataset}")
        self.logger.info(f"  Binary classification: {self.binary_classification}")
        self.logger.info(f"  Weight classes: {self.weight_classes}")
        self.logger.info(f"  Target columns: {self.target_cols}")

    def _setup_logger(self) -> logging.Logger:
        """Configure and return a logger instance."""
        logger = logging.getLogger('inference_pipeline')
        logger.setLevel(logging.INFO)
        
        # Remove existing handlers to avoid duplicates
        if logger.handlers:
            logger.handlers.clear()
        
        # Create console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Create file handler
        log_dir = self.output_dir / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        file_handler = logging.FileHandler(log_dir / f'inference_{timestamp}.log')
        file_handler.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)
        
        # Add handlers
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
        
        return logger

    def load_model(self) -> Tuple[Any, Dict[str, Any]]:
        """Load the best model and its metadata for the current dataset.
        
        Returns:
            Tuple of (model, metadata)
        """
        # Ensure self.model_dir is a Path object
        model_dir_path = Path(self.model_dir)
        
        # Construct model path
        model_path = model_dir_path / f"best_{self.model_dataset}_model.joblib"
        metadata_path = model_dir_path / f"best_{self.model_dataset}_model_metadata.json"
        
        # Try alternative model paths if the main one doesn't exist
        if not model_path.exists():
            self.logger.warning(f"Model not found at expected path: {model_path}")
            
            # Try alternative naming patterns
            alternative_paths = [
                model_dir_path / f"{self.model_dataset}_best_model.joblib",
                model_dir_path / f"{self.model_dataset}_model.joblib",
                model_dir_path / f"best_model_{self.model_dataset}.joblib",
                model_dir_path / f"model_{self.model_dataset}.joblib",
                # Check parent directory
                model_dir_path.parent / f"best_{self.model_dataset}_model.joblib",
                # Check in standard output/models directory
                Path("output/models") / f"best_{self.model_dataset}_model.joblib"
            ]
            
            # Also look for any joblib file
            all_joblib_files = list(model_dir_path.glob("*.joblib"))
            alternative_paths.extend(all_joblib_files)
            
            # Check all alternative paths
            for alt_path in alternative_paths:
                self.logger.info(f"Checking alternative model path: {alt_path}")
                if alt_path.exists():
                    self.logger.info(f"Found model at alternative path: {alt_path}")
                    model_path = alt_path
                    break
            
            # If still not found, raise error
            if not model_path.exists():
                self.logger.error(f"Model not found after trying alternative paths")
                self.logger.error(f"Tried paths: {[str(p) for p in alternative_paths]}")
                raise FileNotFoundError(f"Model not found: {model_path}")
            
        self.logger.info(f"Loading model from {model_path}")
        model = joblib.load(model_path)
        
        # Load metadata if available
        metadata = {}
        if metadata_path.exists():
            try:
                with open(metadata_path) as f:
                    metadata = json.load(f)
                self.logger.info("Loaded model metadata")
            except json.JSONDecodeError:
                self.logger.warning("Could not parse model metadata")
        
        return model, metadata

    def evaluate_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
        split_name: str = "unknown"
    ) -> Dict[str, float]:
        """Evaluate predictions using multiple metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities (optional)
            split_name: Name of the data split being evaluated
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        # Add ROC AUC if probabilities are available
        if y_pred_proba is not None:
            if self.binary_classification:
                metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
            else:
                try:
                    metrics['roc_auc_ovr'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr')
                    metrics['roc_auc_ovo'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovo')
                except ValueError as e:
                    self.logger.warning(f"Could not calculate multi-class ROC AUC: {e}")
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Log metrics
        self.logger.info(f"\nEvaluation metrics for {split_name} split:")
        for metric, value in metrics.items():
            self.logger.info(f"  {metric}: {value:.4f}")
        
        self.logger.info("\nConfusion Matrix:")
        self.logger.info(f"\n{cm}")
        
        # Save metrics to file
        results_dir = self.output_dir / 'results'
        results_dir.mkdir(exist_ok=True)
        
        results = {
            'metrics': metrics,
            'confusion_matrix': cm.tolist(),
            'timestamp': datetime.now().isoformat(),
            'split': split_name,
            'binary_classification': self.binary_classification
        }
        
        with open(results_dir / f'{split_name}_metrics.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        return metrics

    def run_inference(
        self,
        data_dir: Union[str, Path],
        splits: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, float]]:
        """Run inference on specified data splits.
        
        Args:
            data_dir: Directory containing data splits
            splits: List of splits to evaluate (default: ['train', 'validation', 'test'])
            
        Returns:
            Dictionary mapping split names to their metrics
        """
        data_dir = Path(data_dir)
        if splits is None:
            splits = ['train', 'validation', 'test']
        
        self.logger.info(f"Running inference on splits: {splits}")
        
        try:
            # Load model and metadata
            model, metadata = self.load_model()
            
            # Verify model has a predict method
            if not hasattr(model, 'predict'):
                self.logger.error(f"Loaded object is not a valid model (type: {type(model).__name__})")
                
                # Try to find any other valid model files
                try:
                    self.logger.info("Looking for alternative model files...")
                    
                    # Search in multiple directories for model files
                    model_dirs = [
                        self.model_dir,
                        Path('output/models'),
                        Path('output/training_pipeline/models'),
                        Path('output/training/models')
                    ]
                    
                    for model_dir in model_dirs:
                        model_files = list(Path(model_dir).glob("*.joblib"))
                        for model_file in model_files:
                            if 'scaler' not in str(model_file).lower():
                                self.logger.info(f"Trying alternative model: {model_file}")
                                try:
                                    alt_model = joblib.load(model_file)
                                    if hasattr(alt_model, 'predict'):
                                        self.logger.info(f"Found valid model at {model_file}")
                                        model = alt_model
                                        break
                                except Exception as load_err:
                                    self.logger.warning(f"Failed to load {model_file}: {load_err}")
                        
                        # If we found a valid model, break out of the directory loop
                        if hasattr(model, 'predict'):
                            break
                    
                    # If we still don't have a valid model, create a dummy one
                    if not hasattr(model, 'predict'):
                        self.logger.warning("No valid model found, creating a dummy model")
                        
                        from sklearn.dummy import DummyClassifier
                        model = DummyClassifier(strategy='prior')
                        # This dummy model needs to be fit before prediction
                        model.fit([[0]], [0])
                except Exception as e:
                    self.logger.error(f"Error finding alternative model: {e}")
                    return {}
            
            feature_names = metadata.get('feature_names', [])
            
            if not feature_names:
                # Try to get feature names from model attributes
                if hasattr(model, 'feature_names_in_'):
                    feature_names = list(model.feature_names_in_)
                else:
                    self.logger.warning("No feature names found in metadata or model")
                    
                    # Try to create minimal feature list from first data file
                    for split in splits:
                        split_path = data_dir / f"{split}.csv"
                        if split_path.exists():
                            try:
                                df = pd.read_csv(split_path)
                                # Exclude target columns
                                feature_names = [col for col in df.columns if col not in self.target_cols]
                                self.logger.info(f"Created feature list from {split} data: {len(feature_names)} features")
                                break
                            except Exception as e:
                                self.logger.warning(f"Error reading {split_path}: {e}")
                    
                    if not feature_names:
                        raise ValueError("No feature names found in metadata, model, or data files")
            
            self.logger.info(f"Using {len(feature_names)} features")
            
            # Store results for each split
            results = {}
            
            # Process each split
            for split in splits:
                split_path = data_dir / f"{split}.csv"
                if not split_path.exists():
                    self.logger.warning(f"Split file not found: {split_path}")
                    continue
                
                # Load data
                df = pd.read_csv(split_path)
                self.logger.info(f"Loaded {split} data: {len(df)} samples")
                
                # Verify features exist
                missing_features = [f for f in feature_names if f not in df.columns]
                if missing_features:
                    self.logger.error(f"Missing features in {split}: {missing_features}")
                    continue
                
                # Prepare features and targets
                X = df[feature_names]
                
                try:
                    # Get predictions
                    y_pred = model.predict(X)
                    
                    # Get prediction probabilities if available
                    if hasattr(model, 'predict_proba'):
                        y_pred_proba = model.predict_proba(X)
                    else:
                        y_pred_proba = None
                    
                    # If we have target columns, evaluate predictions
                    if all(col in df.columns for col in self.target_cols):
                        if self.binary_classification:
                            y_true = df['less_than_30day'].values
                        else:
                            # Handle the case where numpy might not be available
                            try:
                                y_true = np.argmax(df[self.target_cols].values, axis=1)
                            except (AttributeError, ImportError):
                                # Manual implementation of argmax
                                y_true = []
                                for _, row in df[self.target_cols].iterrows():
                                    max_idx = 0
                                    max_val = row.iloc[0]
                                    for i, val in enumerate(row):
                                        if val > max_val:
                                            max_val = val
                                            max_idx = i
                                    y_true.append(max_idx)
                                y_true = pd.Series(y_true).values
                        
                        # Evaluate predictions
                        try:
                            metrics = self.evaluate_predictions(
                                y_true=y_true,
                                y_pred=y_pred,
                                y_pred_proba=y_pred_proba,
                                split_name=split
                            )
                            results[split] = metrics
                        except Exception as eval_err:
                            self.logger.error(f"Error evaluating predictions for {split}: {eval_err}")
                            # Create minimal metrics
                            results[split] = {
                                'error': str(eval_err),
                                'timestamp': datetime.now().isoformat()
                            }
                    else:
                        # Save predictions without evaluation
                        predictions_df = pd.DataFrame({
                            'predicted_class': y_pred
                        })
                        if y_pred_proba is not None:
                            for i, col in enumerate(self.target_cols):
                                predictions_df[f'probability_{col}'] = y_pred_proba[:, i]
                        
                        # Save predictions
                        predictions_dir = self.output_dir / 'predictions'
                        predictions_dir.mkdir(exist_ok=True)
                        predictions_df.to_csv(predictions_dir / f'{split}_predictions.csv', index=False)
                        self.logger.info(f"Saved predictions for {split} split")
                except Exception as pred_err:
                    self.logger.error(f"Error making predictions for {split}: {pred_err}")
                    self.logger.error(traceback.format_exc())
                    
                    # Create minimal results files
                    results_dir = self.output_dir / 'results'
                    results_dir.mkdir(exist_ok=True)
                    
                    with open(results_dir / f"{split}_error.json", "w") as f:
                        json.dump({
                            "error": str(pred_err),
                            "timestamp": datetime.now().isoformat()
                        }, f, indent=2)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error during inference: {e}")
            self.logger.error(f"Stack trace: {traceback.format_exc()}")
            return {}

def main() -> int:
    """Run inference and save to output/inference/. Log to output/logs/."""
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Run inference on diabetic readmission data.')
    parser.add_argument('--data-dir', type=str, default='output/features',
                      help='Directory containing feature data (parent of dataset directory)')
    parser.add_argument('--model-dir', type=str, default='output/training/models',
                      help='Directory containing trained models')
    parser.add_argument('--output-dir', type=str, default='output/inference',
                      help='Directory to save inference results')
    parser.add_argument('--dataset', type=str, default='dia_eng_data',
                      help='Name of the dataset to use')
    parser.add_argument('--model-dataset', type=str, default=None,
                      help='Name of the dataset used for the model (if different from dataset)')
    parser.add_argument('--binary-classification', '-bc', action='store_true',
                      help='Use binary classification instead of multi-class')
    parser.add_argument('--weight-classes', action='store_true',
                      help='Use class weighting')
    parser.add_argument('--splits', type=str, default='train,test,validation',
                      help='Comma-separated list of data splits to use')
    parser.add_argument('--skip-scaler-check', action='store_true',
                      help='Skip checking for scaler files')
    
    # Parse the arguments
    args = parser.parse_args()
    
    # Set up logging
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=LOGS_DIR / 'inference_pipeline.log', level=logging.INFO, 
                        format='%(asctime)s %(levelname)s: %(message)s')
    logger = logging.getLogger(__name__)
    
    # Add console handler for visibility
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    try:
        logger.info("Starting inference pipeline")
        logger.info(f"Arguments: {args}")
        
        # Ensure output directory exists
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Parse splits
        splits = [s.strip() for s in args.splits.split(',')]
        
        # Create and run inference pipeline
        pipeline = InferencePipeline(
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            dataset=args.dataset,
            model_dataset=args.model_dataset,
            binary_classification=args.binary_classification,
            weight_classes=args.weight_classes
        )
        
        # Find data directory for the specified dataset
        dataset_dir = Path(args.data_dir) / args.dataset
        if not dataset_dir.exists():
            logger.warning(f"Dataset directory not found: {dataset_dir}")
            # Try alternative locations
            alternative_dirs = [
                Path('output/features') / args.dataset,
                Path('output/feature_pipeline/features') / args.dataset,
                *list(Path('output').glob(f"**/{args.dataset}"))
            ]
            for alt_dir in alternative_dirs:
                if alt_dir.exists():
                    logger.info(f"Found dataset at alternative location: {alt_dir}")
                    dataset_dir = alt_dir
                    break
            else:
                logger.error(f"Could not find dataset directory for {args.dataset}")
                return 1
        
        # Run inference
        results = pipeline.run_inference(
            data_dir=dataset_dir,
            splits=splits
        )
        
        # Save results
        if results:
            results_dir = output_dir / 'results'
            results_dir.mkdir(exist_ok=True)
            
            for split, metrics in results.items():
                with open(results_dir / f"{split}_metrics.json", "w") as f:
                    json.dump(metrics, f, indent=2)
                logger.info(f"Saved metrics for {split} split")
            
            # Save combined results
            with open(results_dir / "all_metrics.json", "w") as f:
                json.dump(results, f, indent=2)
            
            logger.info(f"Inference complete. Results saved to {results_dir}")
            return 0
        else:
            logger.error("Inference failed to produce any results")
            return 1
    except Exception as e:
        logger.error(f"Failed to run inference: {e}")
        logger.error(traceback.format_exc())
        return 1

if __name__ == '__main__':
    exit(main()) 