#!/usr/bin/env python3
"""
Fixed Inference Pipeline for Diabetic Readmission Prediction

This module handles model inference and evaluation with proper threshold optimization
and handling of calibrated classifiers.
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
import pandas as pd
from constants import INFERENCE_DIR, FEATURES_DIR, TRAINING_DIR
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, confusion_matrix,
    precision_recall_curve, roc_curve
)
import joblib
import matplotlib.pyplot as plt

# Default target columns for different classification modes
TARGET_COLS_MULTI = ['less_than_30day', 'more_than_30day', 'not_readmitted']
TARGET_COLS_BINARY = ['less_than_30day', 'not_readmitted']

class OptimizedInferencePipeline:
    """Handles model inference and evaluation with threshold optimization."""
    
    def __init__(
        self,
        model_dir: Union[str, Path] = TRAINING_DIR,
        output_dir: Union[str, Path] = INFERENCE_DIR,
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
        
        # Store optimal threshold
        self.optimal_threshold = 0.5
        
        # Log initialization parameters
        self.logger.info(f"Initialized OptimizedInferencePipeline with:")
        self.logger.info(f"  Model directory: {self.model_dir}")
        self.logger.info(f"  Output directory: {self.output_dir}")
        self.logger.info(f"  Dataset: {self.dataset}")
        self.logger.info(f"  Model dataset: {self.model_dataset}")
        self.logger.info(f"  Binary classification: {self.binary_classification}")
        self.logger.info(f"  Weight classes: {self.weight_classes}")
        self.logger.info(f"  Target columns: {self.target_cols}")

    def _setup_logger(self) -> logging.Logger:
        """Configure and return a logger instance."""
        logger = logging.getLogger('optimized_inference_pipeline')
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
        
        # Prevent propagation to root logger to avoid duplicate messages
        logger.propagate = False
        
        return logger

    def load_model(self) -> Tuple[Any, Dict[str, Any]]:
        """Load the best model and its metadata for the current dataset.
        
        Returns:
            Tuple of (model, metadata)
        """
        # Construct model path
        model_path = self.model_dir / f"best_{self.model_dataset}_model.joblib"
        metadata_path = self.model_dir / f"best_{self.model_dataset}_model_metadata.json"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
            
        self.logger.info(f"Loading model from {model_path}")
        model = joblib.load(model_path)
        
        # Log model type and structure
        self.logger.info(f"Model type: {type(model)}")
        if hasattr(model, 'estimator'):
            self.logger.info(f"Base estimator: {type(model.estimator)}")
        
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

    def optimize_threshold(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        metric: str = 'f1'
    ) -> float:
        """Optimize classification threshold based on a specific metric.
        
        Args:
            y_true: True labels
            y_pred_proba: Prediction probabilities for positive class
            metric: Metric to optimize ('f1', 'precision', 'recall', 'balanced_accuracy')
            
        Returns:
            Optimal threshold value
        """
        # Generate threshold candidates
        thresholds = np.linspace(0.01, 0.99, 100)
        scores = []
        
        for threshold in thresholds:
            y_pred_thresh = (y_pred_proba >= threshold).astype(int)
            
            if metric == 'f1':
                score = f1_score(y_true, y_pred_thresh, zero_division=0)
            elif metric == 'precision':
                score = precision_score(y_true, y_pred_thresh, zero_division=0)
            elif metric == 'recall':
                score = recall_score(y_true, y_pred_thresh, zero_division=0)
            elif metric == 'balanced_accuracy':
                score = balanced_accuracy_score(y_true, y_pred_thresh)
            else:
                raise ValueError(f"Unsupported metric: {metric}")
            
            scores.append(score)
        
        # Find optimal threshold
        optimal_idx = np.argmax(scores)
        optimal_threshold = thresholds[optimal_idx]
        optimal_score = scores[optimal_idx]
        
        self.logger.info(f"Optimal threshold for {metric}: {optimal_threshold:.4f} (score: {optimal_score:.4f})")
        
        # Plot threshold optimization curve
        self._plot_threshold_curve(thresholds, scores, optimal_threshold, metric)
        
        return optimal_threshold

    def _plot_threshold_curve(
        self,
        thresholds: np.ndarray,
        scores: np.ndarray,
        optimal_threshold: float,
        metric: str
    ):
        """Plot threshold optimization curve."""
        plt.figure(figsize=(10, 6))
        plt.plot(thresholds, scores, 'b-', linewidth=2, label=f'{metric.title()} Score')
        plt.axvline(x=optimal_threshold, color='r', linestyle='--', 
                   label=f'Optimal Threshold: {optimal_threshold:.4f}')
        plt.xlabel('Threshold')
        plt.ylabel(f'{metric.title()} Score')
        plt.title(f'Threshold Optimization - {metric.title()}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Save plot
        plots_dir = self.output_dir / 'plots'
        plots_dir.mkdir(exist_ok=True)
        plt.savefig(plots_dir / f'threshold_optimization_{metric}.png', dpi=300, bbox_inches='tight')
        plt.close()

    def analyze_model_probabilities(
        self,
        y_pred_proba: np.ndarray,
        y_true: Optional[np.ndarray] = None,
        split_name: str = "unknown"
    ) -> Dict[str, Any]:
        """Analyze prediction probability distributions."""
        prob_stats = {
            'class_0_mean': float(y_pred_proba[:, 0].mean()),
            'class_0_std': float(y_pred_proba[:, 0].std()),
            'class_1_mean': float(y_pred_proba[:, 1].mean()),
            'class_1_std': float(y_pred_proba[:, 1].std()),
            'class_1_min': float(y_pred_proba[:, 1].min()),
            'class_1_max': float(y_pred_proba[:, 1].max()),
            'class_1_median': float(np.median(y_pred_proba[:, 1]))
        }
        
        self.logger.info(f"\nProbability analysis for {split_name}:")
        for key, value in prob_stats.items():
            self.logger.info(f"  {key}: {value:.4f}")
        
        # Plot probability distributions
        self._plot_probability_distributions(y_pred_proba, y_true, split_name)
        
        return prob_stats

    def _plot_probability_distributions(
        self,
        y_pred_proba: np.ndarray,
        y_true: Optional[np.ndarray] = None,
        split_name: str = "unknown"
    ):
        """Plot probability distributions."""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Overall probability distribution
        axes[0].hist(y_pred_proba[:, 1], bins=50, alpha=0.7, edgecolor='black')
        axes[0].set_xlabel('Predicted Probability (Class 1)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title(f'Probability Distribution - {split_name}')
        axes[0].axvline(x=0.5, color='r', linestyle='--', label='Default Threshold (0.5)')
        if hasattr(self, 'optimal_threshold'):
            axes[0].axvline(x=self.optimal_threshold, color='g', linestyle='--', 
                           label=f'Optimal Threshold ({self.optimal_threshold:.3f})')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Probability distribution by true class (if available)
        if y_true is not None:
            class_0_probs = y_pred_proba[y_true == 0, 1]
            class_1_probs = y_pred_proba[y_true == 1, 1]
            
            axes[1].hist(class_0_probs, bins=30, alpha=0.7, label='True Class 0', color='blue')
            axes[1].hist(class_1_probs, bins=30, alpha=0.7, label='True Class 1', color='red')
            axes[1].set_xlabel('Predicted Probability (Class 1)')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title(f'Probability Distribution by True Class - {split_name}')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        else:
            axes[1].text(0.5, 0.5, 'No true labels available', 
                        transform=axes[1].transAxes, ha='center', va='center')
            axes[1].set_title('True Labels Not Available')
        
        plt.tight_layout()
        
        # Save plot
        plots_dir = self.output_dir / 'plots'
        plots_dir.mkdir(exist_ok=True)
        plt.savefig(plots_dir / f'probability_distributions_{split_name}.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()

    def evaluate_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
        split_name: str = "unknown",
        optimize_threshold: bool = True
    ) -> Dict[str, Any]:
        """Evaluate predictions using multiple metrics with threshold optimization.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels (with default threshold)
            y_pred_proba: Prediction probabilities (optional)
            split_name: Name of the data split being evaluated
            optimize_threshold: Whether to optimize threshold on this split
            
        Returns:
            Dictionary of evaluation metrics
        """
        results = {}
        
        # Basic metrics with default threshold
        default_metrics = {
            'default_accuracy': accuracy_score(y_true, y_pred),
            'default_balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
            'default_precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'default_recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'default_f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'default_precision_positive': precision_score(y_true, y_pred, pos_label=1, zero_division=0),
            'default_recall_positive': recall_score(y_true, y_pred, pos_label=1, zero_division=0),
            'default_f1_positive': f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        }
        results.update(default_metrics)
        
        # Add ROC AUC if probabilities are available
        if y_pred_proba is not None:
            if self.binary_classification:
                results['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
            
            # Analyze probability distributions
            prob_stats = self.analyze_model_probabilities(y_pred_proba, y_true, split_name)
            results['probability_stats'] = prob_stats
            
            # Optimize threshold if requested and this is training/validation data
            if optimize_threshold and split_name in ['train', 'validation']:
                # For imbalanced data, optimize for balanced accuracy instead of F1
                optimal_threshold = self.optimize_threshold(y_true, y_pred_proba[:, 1], metric='balanced_accuracy')
                self.optimal_threshold = optimal_threshold
                results['optimal_threshold'] = optimal_threshold
                
                # Evaluate with optimal threshold
                y_pred_optimal = (y_pred_proba[:, 1] >= optimal_threshold).astype(int)
                
                optimal_metrics = {
                    'optimal_accuracy': accuracy_score(y_true, y_pred_optimal),
                    'optimal_balanced_accuracy': balanced_accuracy_score(y_true, y_pred_optimal),
                    'optimal_precision_weighted': precision_score(y_true, y_pred_optimal, average='weighted', zero_division=0),
                    'optimal_recall_weighted': recall_score(y_true, y_pred_optimal, average='weighted', zero_division=0),
                    'optimal_f1_weighted': f1_score(y_true, y_pred_optimal, average='weighted', zero_division=0),
                    'optimal_precision_positive': precision_score(y_true, y_pred_optimal, pos_label=1, zero_division=0),
                    'optimal_recall_positive': recall_score(y_true, y_pred_optimal, pos_label=1, zero_division=0),
                    'optimal_f1_positive': f1_score(y_true, y_pred_optimal, pos_label=1, zero_division=0)
                }
                results.update(optimal_metrics)
                
                # Calculate confusion matrices
                results['default_confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
                results['optimal_confusion_matrix'] = confusion_matrix(y_true, y_pred_optimal).tolist()
                
                self.logger.info(f"\nEvaluation metrics for {split_name} split:")
                self.logger.info("DEFAULT THRESHOLD (0.5):")
                for metric in ['default_accuracy', 'default_balanced_accuracy', 'default_f1_positive', 'roc_auc']:
                    if metric in results:
                        self.logger.info(f"  {metric}: {results[metric]:.4f}")
                
                self.logger.info(f"\nOPTIMAL THRESHOLD ({optimal_threshold:.4f}):")
                for metric in ['optimal_accuracy', 'optimal_balanced_accuracy', 'optimal_f1_positive']:
                    if metric in results:
                        self.logger.info(f"  {metric}: {results[metric]:.4f}")
                
                self.logger.info(f"\nDefault Confusion Matrix:\n{np.array(results['default_confusion_matrix'])}")
                self.logger.info(f"\nOptimal Confusion Matrix:\n{np.array(results['optimal_confusion_matrix'])}")
            else:
                # Use stored optimal threshold for test evaluation
                if hasattr(self, 'optimal_threshold'):
                    y_pred_optimal = (y_pred_proba[:, 1] >= self.optimal_threshold).astype(int)
                    
                    optimal_metrics = {
                        'optimal_accuracy': accuracy_score(y_true, y_pred_optimal),
                        'optimal_balanced_accuracy': balanced_accuracy_score(y_true, y_pred_optimal),
                        'optimal_f1_positive': f1_score(y_true, y_pred_optimal, pos_label=1, zero_division=0)
                    }
                    results.update(optimal_metrics)
                    results['used_threshold'] = self.optimal_threshold
                    results['optimal_confusion_matrix'] = confusion_matrix(y_true, y_pred_optimal).tolist()
                    
                    self.logger.info(f"\nEvaluation metrics for {split_name} split (using threshold {self.optimal_threshold:.4f}):")
                    for metric in ['optimal_accuracy', 'optimal_balanced_accuracy', 'optimal_f1_positive', 'roc_auc']:
                        if metric in results:
                            self.logger.info(f"  {metric}: {results[metric]:.4f}")
                    
                    self.logger.info(f"\nOptimal Confusion Matrix:\n{np.array(results['optimal_confusion_matrix'])}")
        
        # Save detailed results
        results_dir = self.output_dir / 'results'
        results_dir.mkdir(exist_ok=True)
        
        results_with_metadata = {
            'metrics': results,
            'timestamp': datetime.now().isoformat(),
            'split': split_name,
            'binary_classification': self.binary_classification
        }
        
        with open(results_dir / f'{split_name}_detailed_metrics.json', 'w') as f:
            json.dump(results_with_metadata, f, indent=2)
        
        return results

    def run_inference(
        self,
        data_dir: Union[str, Path],
        splits: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """Run inference on specified data splits with threshold optimization.
        
        Args:
            data_dir: Directory containing data splits
            splits: List of splits to evaluate (default: ['train', 'validation', 'test'])
            
        Returns:
            Dictionary mapping split names to their metrics
        """
        data_dir = Path(data_dir)
        if splits is None:
            splits = ['train', 'validation', 'test']
        
        self.logger.info(f"Running optimized inference on splits: {splits}")
        
        try:
            # Load model and metadata
            model, metadata = self.load_model()
            
            feature_names = metadata.get('feature_names', [])
            if not feature_names:
                raise ValueError("No feature names found in metadata")
            
            self.logger.info(f"Using {len(feature_names)} features: {feature_names}")
            
            # Store results for each split
            results = {}
            
            # Process splits in order: train first (for threshold optimization)
            ordered_splits = []
            if 'train' in splits:
                ordered_splits.append('train')
            if 'validation' in splits:
                ordered_splits.append('validation')
            for split in splits:
                if split not in ordered_splits:
                    ordered_splits.append(split)
            
            # Process each split
            for split in ordered_splits:
                split_path = data_dir / f"{split}.csv"
                if not split_path.exists():
                    self.logger.warning(f"Split file not found: {split_path}")
                    continue
                
                # Load data
                df = pd.read_csv(split_path)
                self.logger.info(f"Loaded {split} data: {len(df)} samples")
                
                # Prepare features and targets
                X = df[feature_names]
                
                # Get predictions
                y_pred = model.predict(X)
                y_pred_proba = model.predict_proba(X)
                
                # Prepare true labels
                if self.binary_classification:
                    y_true = df['less_than_30day'].values
                else:
                    y_true = np.argmax(df[self.target_cols].values, axis=1)
                
                # Evaluate predictions (optimize threshold on train/validation)
                optimize_on_this_split = split in ['train', 'validation']
                metrics = self.evaluate_predictions(
                    y_true=y_true,
                    y_pred=y_pred,
                    y_pred_proba=y_pred_proba,
                    split_name=split,
                    optimize_threshold=optimize_on_this_split
                )
                results[split] = metrics
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error during inference: {e}")
            self.logger.error(f"Stack trace: {traceback.format_exc()}")
            return {}

def main() -> int:
    """Run optimized inference with threshold optimization."""
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Run optimized inference on diabetic readmission data.')
    parser.add_argument('--data-dir', type=str, default=FEATURES_DIR,
                      help='Directory containing feature data')
    parser.add_argument('--model-dir', type=str, default=TRAINING_DIR,
                      help='Directory containing trained models')
    parser.add_argument('--output-dir', type=str, default=INFERENCE_DIR,
                      help='Directory to save inference results')
    parser.add_argument('--dataset', type=str, default='dia_eng_data',
                      help='Name of the dataset to use')
    parser.add_argument('--model-dataset', type=str, default=None,
                      help='Name of the dataset used for the model')
    parser.add_argument('--binary-classification', '-bc', action='store_true',
                      help='Use binary classification')
    parser.add_argument('--splits', type=str, default='train,validation,test',
                      help='Comma-separated list of data splits to use')
    parser.add_argument('--skip-scaler-check', action='store_true',
                      help='Skip checking for scaler files')
    
    args = parser.parse_args()
    
    try:
        # Create and run inference pipeline
        pipeline = OptimizedInferencePipeline(
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            dataset=args.dataset,
            model_dataset=args.model_dataset,
            binary_classification=args.binary_classification
        )
        
        # Find data directory
        dataset_dir = Path(args.data_dir) / args.dataset
        if not dataset_dir.exists():
            print(f"Dataset directory not found: {dataset_dir}")
            return 1
        
        # Parse splits
        splits = [s.strip() for s in args.splits.split(',')]
        
        # Run inference
        results = pipeline.run_inference(
            data_dir=dataset_dir,
            splits=splits
        )
        
        if results:
            print(f"Optimized inference complete. Results saved to {pipeline.output_dir}")
            return 0
        else:
            print("Inference failed")
            return 1
    except Exception as e:
        print(f"Failed to run optimized inference: {e}")
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    exit(main()) 