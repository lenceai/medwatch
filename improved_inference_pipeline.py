#!/usr/bin/env python3
"""
Improved Inference Pipeline for Diabetic Readmission Prediction

This module provides enhanced inference capabilities with better handling of:
- Class imbalance
- Threshold optimization
- Model calibration
- Comprehensive evaluation metrics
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
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, confusion_matrix,
    classification_report, matthews_corrcoef, cohen_kappa_score,
    precision_recall_curve, roc_curve, auc, average_precision_score
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Import constants
from constants import DEFAULT_FEATURE_SET

# Default target columns
TARGET_COLS_BINARY = ['less_than_30day', 'not_readmitted']

class ImprovedInferencePipeline:
    """Enhanced inference pipeline with better handling of imbalanced data."""
    
    def __init__(
        self,
        model_dir: Union[str, Path] = 'output/training',
        output_dir: Union[str, Path] = 'output/inference',
        dataset: str = 'dia_eng_data',
        model_dataset: Optional[str] = None,
        binary_classification: bool = True,
        calibrate_probabilities: bool = True
    ):
        """Initialize the improved inference pipeline.
        
        Args:
            model_dir: Directory containing trained models
            output_dir: Directory to save inference results
            dataset: Name of the dataset to use
            model_dataset: Name of the dataset used for the model
            binary_classification: Whether to use binary classification
            calibrate_probabilities: Whether to calibrate model probabilities
        """
        self.model_dir = Path(model_dir)
        self.output_dir = Path(output_dir)
        self.dataset = dataset
        self.model_dataset = model_dataset if model_dataset else dataset
        self.binary_classification = binary_classification
        self.calibrate_probabilities = calibrate_probabilities
        self.target_cols = TARGET_COLS_BINARY
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.logger = self._setup_logger()
        
        # Store the single optimal threshold loaded from metadata
        self.optimal_threshold: float = 0.5
        
        # Log initialization
        self.logger.info("Initialized ImprovedInferencePipeline")
        self.logger.info(f"  Dataset: {self.dataset}")
        self.logger.info(f"  Model dataset: {self.model_dataset}")
        self.logger.info(f"  Output directory: {self.output_dir}")

    def _setup_logger(self) -> logging.Logger:
        """Configure and return a logger instance."""
        logger = logging.getLogger('improved_inference')
        logger.setLevel(logging.INFO)
        
        if logger.handlers:
            logger.handlers.clear()
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # File handler
        log_dir = self.output_dir / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        file_handler = logging.FileHandler(log_dir / f'improved_inference_{timestamp}.log')
        
        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)
        
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
        logger.propagate = False
        
        return logger

    def load_model(self) -> Tuple[Any, Dict[str, Any]]:
        """Load model with enhanced error handling and validation."""
        model_path = self.model_dir / f"best_{self.model_dataset}_model.joblib"
        metadata_path = self.model_dir / f"best_{self.model_dataset}_model_metadata.json"
        
        if not model_path.exists():
            # Try alternative paths
            alt_paths = [
                self.model_dir / f"{self.model_dataset}_best_model.joblib",
                self.model_dir / "best_model.joblib",
                Path("output/models") / f"best_{self.model_dataset}_model.joblib"
            ]
            
            for alt_path in alt_paths:
                if alt_path.exists():
                    model_path = alt_path
                    self.logger.info(f"Found model at alternative path: {model_path}")
                    break
            else:
                raise FileNotFoundError(f"Model not found. Searched paths: {[model_path] + alt_paths}")
        
        self.logger.info(f"Loading model from {model_path}")
        model = joblib.load(model_path)
        
        # Load metadata
        metadata = {}
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)
        
        # Load the optimal threshold from metadata
        self.optimal_threshold = metadata.get('optimal_threshold', 0.5)
        self.logger.info(f"Loaded optimal threshold from metadata: {self.optimal_threshold:.4f}")
        
        return model, metadata

    def calculate_class_weights(self, y_true: np.ndarray) -> Dict[int, float]:
        """Calculate class weights for imbalanced data."""
        unique, counts = np.unique(y_true, return_counts=True)
        total = len(y_true)
        
        # Calculate balanced weights
        weights = {}
        for cls, count in zip(unique, counts):
            weights[cls] = total / (len(unique) * count)
        
        self.logger.info(f"Class distribution: {dict(zip(unique, counts))}")
        self.logger.info(f"Class weights: {weights}")
        
        return weights

    def evaluate_with_threshold(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        threshold: float
    ) -> Dict[str, Any]:
        """Evaluate model performance using a single, specified threshold."""
        y_pred = (y_pred_proba >= threshold).astype(int)
        return self._calculate_metrics(y_true, y_pred, y_pred_proba)

    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate comprehensive metrics for evaluation."""
        # Basic metrics
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'mcc': matthews_corrcoef(y_true, y_pred),
            'cohen_kappa': cohen_kappa_score(y_true, y_pred)
        }
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['true_positives'] = int(tp)
        
        # Additional metrics
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive Predictive Value
        metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
        
        # Probabilistic metrics if available
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            metrics['average_precision'] = average_precision_score(y_true, y_pred_proba)
        
        return metrics

    def create_evaluation_report(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        split_name: str
    ) -> Dict[str, Any]:
        """Create comprehensive evaluation report with visualizations."""
        self.logger.info(f"\nCreating evaluation report for {split_name} split...")
        
        # Use the single, pre-loaded optimal threshold
        y_pred = (y_pred_proba >= self.optimal_threshold).astype(int)
        
        # Get evaluation metrics
        evaluation_metrics = self._calculate_metrics(y_true, y_pred, y_pred_proba)
        
        # Create visualizations
        self._create_performance_plots(y_true, y_pred_proba, self.optimal_threshold, split_name)
        
        # Generate report
        report = {
            'split': split_name,
            'timestamp': datetime.now().isoformat(),
            'class_distribution': dict(zip(*np.unique(y_true, return_counts=True))),
            'optimal_threshold_used': self.optimal_threshold,
            'evaluation_metrics': evaluation_metrics,
            'recommendations': self._generate_recommendations(evaluation_metrics)
        }
        
        # Save report
        report_path = self.output_dir / 'reports'
        report_path.mkdir(exist_ok=True)
        with open(report_path / f'{split_name}_evaluation_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        # Log summary
        self._log_evaluation_summary(report)
        
        return report

    def _create_performance_plots(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        threshold: float,
        split_name: str
    ):
        """Create comprehensive performance visualization plots."""
        plots_dir = self.output_dir / 'plots' / split_name
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. ROC Curve
        plt.figure(figsize=(10, 8))
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {split_name}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig(plots_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Precision-Recall Curve
        plt.figure(figsize=(10, 8))
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        avg_precision = average_precision_score(y_true, y_pred_proba)
        
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AP = {avg_precision:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {split_name}')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.savefig(plots_dir / 'precision_recall_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Confusion Matrix for the optimal threshold
        plt.figure(figsize=(10, 8))
        y_pred_optimal = (y_pred_proba >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred_optimal)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Not Readmitted', 'Readmitted'],
                    yticklabels=['Not Readmitted', 'Readmitted'])
        plt.title(f'Confusion Matrix (Threshold = {threshold:.3f}) - {split_name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig(plots_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Probability Distribution
        plt.figure(figsize=(12, 8))
        
        # Overall distribution
        plt.subplot(2, 1, 1)
        plt.hist(y_pred_proba, bins=50, alpha=0.7, edgecolor='black')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Frequency')
        plt.title('Overall Probability Distribution')
        plt.grid(True, alpha=0.3)
        plt.axvline(x=threshold, color='r', linestyle='--', label=f'Optimal Threshold ({threshold:.3f})')
        plt.legend()
        
        # Distribution by class
        plt.subplot(2, 1, 2)
        for class_val in [0, 1]:
            class_probs = y_pred_proba[y_true == class_val]
            plt.hist(class_probs, bins=30, alpha=0.6, 
                    label=f'Class {class_val} (n={len(class_probs)})')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Frequency')
        plt.title('Probability Distribution by True Class')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'probability_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _generate_recommendations(self, metrics: Dict) -> List[str]:
        """Generate recommendations based on evaluation results."""
        recommendations = []
        
        if metrics['balanced_accuracy'] < 0.6:
            recommendations.append("Model shows poor balanced accuracy. Consider retraining with class balancing.")
        
        if metrics['recall'] < 0.3:
            recommendations.append("Very low recall. Model misses most positive cases.")
        
        if metrics['mcc'] < 0.1:
            recommendations.append("MCC indicates poor overall performance. Model may need architectural changes.")
        
        return recommendations

    def _log_evaluation_summary(self, report: Dict):
        """Log a summary of the evaluation report."""
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"EVALUATION SUMMARY - {report['split'].upper()}")
        self.logger.info(f"{'='*60}")
        
        # Class distribution
        self.logger.info(f"Class Distribution: {report['class_distribution']}")
        
        # Best performing threshold
        self.logger.info(f"Using Optimal Threshold: {report['optimal_threshold_used']:.4f}")
        
        # Key metrics comparison
        metrics = report['evaluation_metrics']
        
        self.logger.info("\nKey Metrics:")
        for metric_name in ['balanced_accuracy', 'f1', 'mcc', 'recall', 'precision']:
            if metric_name in metrics:
                self.logger.info(f"  {metric_name}: {metrics[metric_name]:.4f}")
        
        # Recommendations
        if report['recommendations']:
            self.logger.info("\nRecommendations:")
            for rec in report['recommendations']:
                self.logger.info(f"  - {rec}")
        
        self.logger.info(f"{'='*60}\n")

    def run_inference(
        self,
        data_dir: Union[str, Path],
        splits: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Run improved inference with comprehensive evaluation."""
        data_dir = Path(data_dir)
        if splits is None:
            splits = ['train', 'validation', 'test']
        
        self.logger.info(f"Running improved inference on {self.dataset}")
        self.logger.info(f"Data directory: {data_dir}")
        self.logger.info(f"Splits to process: {splits}")
        
        try:
            # Load model
            model, metadata = self.load_model()
            
            # Use the centralized feature set
            feature_names = DEFAULT_FEATURE_SET
            
            if not feature_names:
                raise ValueError("Feature set from constants is empty.")
            
            self.logger.info(f"Using {len(feature_names)} features from constants.py")
            
            # Process each split
            results = {}
            for split in splits:
                split_path = data_dir / f"{split}.csv"
                if not split_path.exists():
                    self.logger.warning(f"Split file not found: {split_path}")
                    continue
                
                # Load data
                df = pd.read_csv(split_path)
                self.logger.info(f"\nProcessing {split} split: {len(df)} samples")
                
                # Prepare features
                X = df[feature_names]
                y_true = df['less_than_30day'].values
                
                # Get predictions
                y_pred_proba = model.predict_proba(X)[:, 1]
                
                # Create evaluation report
                report = self.create_evaluation_report(y_true, y_pred_proba, split)
                results[split] = report
            
            # Save overall results
            overall_results = {
                'dataset': self.dataset,
                'model_dataset': self.model_dataset,
                'timestamp': datetime.now().isoformat(),
                'feature_names': feature_names,
                'split_results': results
            }
            
            with open(self.output_dir / 'overall_results.json', 'w') as f:
                json.dump(overall_results, f, indent=2)
            
            return overall_results
            
        except Exception as e:
            self.logger.error(f"Error during inference: {e}")
            self.logger.error(traceback.format_exc())
            return {}

def main():
    """Main function to run improved inference."""
    parser = argparse.ArgumentParser(description='Run improved inference pipeline')
    parser.add_argument('--data-dir', type=str, default='output/features',
                      help='Directory containing feature data')
    parser.add_argument('--model-dir', type=str, default='output/training',
                      help='Directory containing trained models')
    parser.add_argument('--output-dir', type=str, default='output/improved_inference',
                      help='Directory to save results')
    parser.add_argument('--dataset', type=str, required=True,
                      help='Dataset name (e.g., dia_eng_data, dia_eng_data_drift_aligned)')
    parser.add_argument('--model-dataset', type=str, default=None,
                      help='Model dataset name if different from dataset')
    parser.add_argument('--splits', type=str, default='train,validation,test',
                      help='Comma-separated list of splits')
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = ImprovedInferencePipeline(
        model_dir=args.model_dir,
        output_dir=Path(args.output_dir) / args.dataset,
        dataset=args.dataset,
        model_dataset=args.model_dataset
    )
    
    # Run inference
    dataset_dir = Path(args.data_dir) / args.dataset
    splits = [s.strip() for s in args.splits.split(',')]
    
    results = pipeline.run_inference(dataset_dir, splits)
    
    if results:
        print(f"\nImproved inference completed successfully!")
        print(f"Results saved to: {pipeline.output_dir}")
        return 0
    else:
        print("\nInference failed!")
        return 1

if __name__ == '__main__':
    exit(main()) 