#!/usr/bin/env python3
"""
Drift Detection Pipeline for Diabetic Readmission Prediction

This module implements data drift detection using Evidently to monitor if incoming data
has diverged from the training data distribution, which could indicate model performance degradation.
When drift is detected, the system recommends model retraining.
"""

import os
import sys
import json
import logging
import argparse
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Tuple, Set

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
# Update Evidently imports for newer versions
try:
    # Try newer Evidently version (0.4.x+)
    from evidently.column_mapping import ColumnMapping
except ImportError:
    try:
        # Try older Evidently version
        from evidently import ColumnMapping
    except ImportError:
        print("Error: Evidently library compatibility issue. Please install version 0.4.0:")
        print("pip install evidently==0.4.0")
        sys.exit(1)

# Import other Evidently components with comprehensive version handling
evidently_imported = False

# Try importing with structure for version 0.4.0 (recommended version)
try:
    from evidently.report import Report
    from evidently.metrics import DataDriftTable, DatasetDriftMetric, ColumnDriftMetric
    from evidently.test_suite import TestSuite
    from evidently.tests import DataDriftTestPreset
    evidently_imported = True
except ImportError:
    pass

# If the first attempt failed, try newer Evidently version structure (0.5.x+)
if not evidently_imported:
    try:
        from evidently.report import Report
        from evidently.metrics import DataDriftTable, DatasetDriftMetric, ColumnDriftMetric
        from evidently.test_suite import TestSuite
        try:
            # In some versions, DataDriftTestPreset is in test_preset
            from evidently.test_preset import DataDriftTestPreset
        except ImportError:
            try:
                # In other versions, it might be in test_presets (plural)
                from evidently.test_presets import DataDriftTestPreset
            except ImportError:
                # Alternative approach - use DataDriftPreset if available
                try:
                    from evidently.tests import DataDriftPreset as DataDriftTestPreset
                except ImportError:
                    print("Could not import DataDriftTestPreset. Please install Evidently version 0.4.0:")
                    print("pip install evidently==0.4.0")
                    sys.exit(1)
        evidently_imported = True
    except ImportError as e:
        print(f"Error importing Evidently components: {e}")
        print("Please install Evidently version 0.4.0: pip install evidently==0.4.0")
        sys.exit(1)

# List of available dataset types
AVAILABLE_DATASETS = [
    'dia_eng_data',       # Standard diabetic data
    'dia_eng_data_drift', # Diabetic data with drift
    'syn_eng_data',       # Synthetic data
    'syn_eng_data_drift'  # Synthetic data with drift
]

class DriftPipeline:
    """Detects and analyzes data drift between reference and current datasets."""
    
    def __init__(
        self,
        reference_data_dir: Union[str, Path] = 'output/features',
        current_data_dir: Union[str, Path] = 'output/features',
        output_dir: Union[str, Path] = 'output/drift',
        dataset: str = 'dia_eng_data',
        binary_classification: bool = False,
        drift_threshold: float = 0.05,
        feature_importance_threshold: float = 0.1
    ):
        """Initialize the drift detection pipeline.
        
        Args:
            reference_data_dir: Directory containing reference data (usually training data)
            current_data_dir: Directory containing current data to check for drift
            output_dir: Directory to save drift detection results
            dataset: Name of the dataset to use
            binary_classification: Whether to use binary classification
            drift_threshold: Threshold for overall dataset drift (p-value)
            feature_importance_threshold: Threshold for important feature drift
        """
        self.reference_data_dir = Path(reference_data_dir)
        self.current_data_dir = Path(current_data_dir)
        self.output_dir = Path(output_dir)
        self.dataset = dataset
        self.binary_classification = binary_classification
        self.drift_threshold = drift_threshold
        self.feature_importance_threshold = feature_importance_threshold
        
        # Determine target columns based on classification mode
        from inference_pipeline import TARGET_COLS_BINARY, TARGET_COLS_MULTI
        self.target_cols = TARGET_COLS_BINARY if binary_classification else TARGET_COLS_MULTI
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.logger = self._setup_logger()
        
        # Log initialization parameters
        self.logger.info(f"Initialized DriftPipeline with:")
        self.logger.info(f"  Reference data directory: {self.reference_data_dir}")
        self.logger.info(f"  Current data directory: {self.current_data_dir}")
        self.logger.info(f"  Output directory: {self.output_dir}")
        self.logger.info(f"  Dataset: {self.dataset}")
        self.logger.info(f"  Binary classification: {self.binary_classification}")
        self.logger.info(f"  Drift threshold: {self.drift_threshold}")
        self.logger.info(f"  Feature importance threshold: {self.feature_importance_threshold}")

    def _setup_logger(self) -> logging.Logger:
        """Configure and return a logger instance."""
        logger = logging.getLogger('drift_pipeline')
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
        file_handler = logging.FileHandler(log_dir / f'drift_{timestamp}.log')
        file_handler.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)
        
        # Add handlers
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
        
        return logger

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load reference and current datasets from various possible locations.
        
        This method tries multiple possible locations for the dataset files,
        making it more robust to different directory structures.
        
        Returns:
            Tuple of (reference_data, current_data)
        """
        # Define possible paths for reference data (usually train split)
        ref_paths = [
            self.reference_data_dir / self.dataset / "train.csv",  # Standard path
            self.reference_data_dir / f"{self.dataset}_train.csv", # Alternative path format
            Path("output") / "features" / self.dataset / "train.csv", # Default output location
            Path("output") / "data" / f"{self.dataset}.csv", # Output from data_eng_pipeline
            Path(f"{self.dataset}_train.csv")  # Root directory
        ]
        
        # Define possible paths for current data (usually test split)
        current_paths = [
            self.current_data_dir / self.dataset / "test.csv",  # Standard path
            self.current_data_dir / f"{self.dataset}_test.csv", # Alternative path format
            Path("output") / "features" / self.dataset / "test.csv", # Default output location
            Path("output") / "data" / f"{self.dataset}_drift.csv", # Output from data_eng_pipeline with drift
            Path(f"{self.dataset}_test.csv")  # Root directory
        ]
        
        # Try to load reference data
        reference_data = None
        for path in ref_paths:
            if path.exists():
                self.logger.info(f"Loading reference data from {path}")
                try:
                    reference_data = pd.read_csv(path)
                    self.logger.info(f"Loaded reference data: {len(reference_data)} samples")
                    break
                except Exception as e:
                    self.logger.warning(f"Error loading from {path}: {e}")
        
        if reference_data is None:
            self.logger.error(f"Reference data not found. Tried paths: {[str(p) for p in ref_paths]}")
            raise FileNotFoundError(f"Reference data not found for dataset {self.dataset}")
        
        # Try to load current data
        current_data = None
        for path in current_paths:
            if path.exists():
                self.logger.info(f"Loading current data from {path}")
                try:
                    current_data = pd.read_csv(path)
                    self.logger.info(f"Loaded current data: {len(current_data)} samples")
                    break
                except Exception as e:
                    self.logger.warning(f"Error loading from {path}: {e}")
        
        if current_data is None:
            self.logger.error(f"Current data not found. Tried paths: {[str(p) for p in current_paths]}")
            raise FileNotFoundError(f"Current data not found for dataset {self.dataset}")
        
        return reference_data, current_data

    def load_model_metadata(self) -> Dict[str, Any]:
        """Load metadata from the best model to get feature importance.
        
        Returns:
            Dictionary containing model metadata
        """
        # Try multiple possible paths for model metadata
        model_dir_paths = [
            Path('output/training/models'),
            Path('output/models'),
            Path('models')
        ]
        
        metadata = {}
        for model_dir in model_dir_paths:
            metadata_path = model_dir / f"best_{self.dataset}_model_metadata.json"
            
            if metadata_path.exists():
                try:
                    with open(metadata_path) as f:
                        metadata = json.load(f)
                    self.logger.info(f"Loaded model metadata from {metadata_path}")
                    return metadata
                except json.JSONDecodeError:
                    self.logger.warning(f"Could not parse model metadata from {metadata_path}")
        
        self.logger.warning(f"Model metadata not found in any of these locations: {[str(p) for p in model_dir_paths]}")
        return {}

    def get_important_features(self, metadata: Dict[str, Any]) -> List[str]:
        """Extract important features from model metadata.
        
        Args:
            metadata: Model metadata dictionary
            
        Returns:
            List of important feature names
        """
        # Get feature importance from metadata if available
        feature_importance = metadata.get('feature_importance', {})
        if not feature_importance:
            self.logger.warning("No feature importance found in metadata")
            return []
        
        # Convert to list of tuples and sort by importance
        importance_list = [(name, value) for name, value in feature_importance.items()]
        importance_list.sort(key=lambda x: x[1], reverse=True)
        
        # Filter by importance threshold
        important_features = [name for name, value in importance_list 
                            if value >= self.feature_importance_threshold]
        
        self.logger.info(f"Identified {len(important_features)} important features")
        return important_features

    def detect_drift(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> Dict[str, Any]:
        """Detect data drift between reference and current datasets.
        
        Args:
            reference_data: Reference dataset (training data)
            current_data: Current dataset to check for drift
            
        Returns:
            Dictionary with drift detection results
        """
        self.logger.info("Starting drift detection analysis")
        
        # Load model metadata to get important features
        metadata = self.load_model_metadata()
        important_features = self.get_important_features(metadata)
        
        # Get feature names (either all features or from metadata)
        if 'feature_names' in metadata:
            feature_names = metadata['feature_names']
        else:
            # Exclude target columns from feature names
            feature_names = [col for col in reference_data.columns 
                           if col not in self.target_cols]
        
        self.logger.info(f"Using {len(feature_names)} features for drift detection")
        
        # Ensure feature_names are in both datasets
        missing_in_reference = [f for f in feature_names if f not in reference_data.columns]
        missing_in_current = [f for f in feature_names if f not in current_data.columns]
        
        if missing_in_reference or missing_in_current:
            self.logger.warning(f"Features missing in reference data: {missing_in_reference}")
            self.logger.warning(f"Features missing in current data: {missing_in_current}")
            # Use only features present in both datasets
            feature_names = [f for f in feature_names if f in reference_data.columns and f in current_data.columns]
            self.logger.info(f"Using {len(feature_names)} common features after removing missing ones")
        
        # Set up column mapping for Evidently
        column_mapping = ColumnMapping()
        column_mapping.numerical_features = [f for f in feature_names 
                                           if pd.api.types.is_numeric_dtype(reference_data[f])]
        column_mapping.categorical_features = [f for f in feature_names 
                                             if not pd.api.types.is_numeric_dtype(reference_data[f])]
        
        # Create Evidently Report
        drift_report = Report(metrics=[
            DatasetDriftMetric(),
            DataDriftTable(),
        ])
        
        # Run the report
        drift_report.run(reference_data=reference_data, current_data=current_data, 
                         column_mapping=column_mapping)
        
        # Create TestSuite for more detailed analysis
        drift_tests = TestSuite(tests=[
            DataDriftTestPreset(),
        ])
        
        # Run the test suite
        drift_tests.run(reference_data=reference_data, current_data=current_data,
                       column_mapping=column_mapping)
        
        # Extract results
        drift_results = {}
        
        # Get dataset drift from report
        metrics_json = drift_report.json()
        metrics_dict = json.loads(metrics_json)
        
        # Extract dataset drift
        for metric in metrics_dict['metrics']:
            if metric['metric'] == 'DatasetDriftMetric':
                drift_results['dataset_drift'] = {
                    'drift_detected': metric['result']['dataset_drift'],
                    'share_of_drifted_columns': metric['result']['share_of_drifted_columns'],
                    'drift_score': metric['result'].get('dataset_drift_score', None),
                }
        
        # Extract column drift from test suite
        test_results = drift_tests.as_dict()
        column_results = {}
        
        # Parse test results to get column-level drift
        for test in test_results['tests']:
            if test['name'] == 'Data Drift':
                for feature_test in test['details']['feature_status']:
                    feature_name = feature_test['feature_name']
                    column_results[feature_name] = {
                        'drift_detected': feature_test['status'] == 'FAIL',
                        'p_value': feature_test.get('p_value', None),
                        'drift_score': feature_test.get('drift_score', None),
                    }
        
        drift_results['column_drift'] = column_results
        
        # Analyze important features specifically
        if important_features:
            important_drift = {f: column_results.get(f, {}) for f in important_features}
            important_drift_detected = any(result.get('drift_detected', False) 
                                        for result in important_drift.values())
            drift_results['important_features_drift'] = {
                'features': important_drift,
                'drift_detected': important_drift_detected
            }
        
        # Save drift detection results
        self._save_drift_results(drift_results)
        
        # Save visualization
        self._save_drift_visualization(drift_report)
        
        return drift_results

    def _save_drift_results(self, drift_results: Dict[str, Any]) -> None:
        """Save drift detection results to a file.
        
        Args:
            drift_results: Dictionary with drift detection results
        """
        results_dir = self.output_dir / 'results'
        results_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_path = results_dir / f"{self.dataset}_drift_{timestamp}.json"
        
        # Add timestamp and dataset info
        drift_results['timestamp'] = datetime.now().isoformat()
        drift_results['dataset'] = self.dataset
        drift_results['binary_classification'] = self.binary_classification
        
        with open(results_path, 'w') as f:
            json.dump(drift_results, f, indent=2)
        
        self.logger.info(f"Saved drift detection results to {results_path}")

    def _save_drift_visualization(self, drift_report: Report) -> None:
        """Save drift report visualization to the output directory.
        
        Args:
            drift_report: Evidently report object
        """
        plots_dir = self.output_dir / 'plots' / self.dataset
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        html_path = plots_dir / f"drift_report_{timestamp}.html"
        
        # Save report as HTML
        drift_report.save_html(str(html_path))
        self.logger.info(f"Saved drift visualization to {html_path}")

    def check_drift_and_recommend(self, drift_results: Dict[str, Any]) -> bool:
        """Check drift results and recommend retraining if needed.
        
        Args:
            drift_results: Dictionary with drift detection results
            
        Returns:
            True if retraining is recommended, False otherwise
        """
        # Check overall dataset drift
        dataset_drift = drift_results.get('dataset_drift', {})
        dataset_drift_detected = dataset_drift.get('drift_detected', False)
        
        # Check important features drift
        important_features_drift = drift_results.get('important_features_drift', {})
        important_drift_detected = important_features_drift.get('drift_detected', False)
        
        # Determine if retraining is needed
        retraining_needed = dataset_drift_detected or important_drift_detected
        
        # Log recommendations
        if retraining_needed:
            self.logger.warning("=" * 80)
            self.logger.warning(" DATA DRIFT DETECTED! RETRAINING RECOMMENDED ")
            self.logger.warning("=" * 80)
            
            # Log details about detected drift
            if dataset_drift_detected:
                share_drifted = dataset_drift.get('share_of_drifted_columns', 0)
                self.logger.warning(f"Dataset drift detected with {share_drifted:.2%} of columns drifted")
            
            if important_drift_detected:
                important_drifted = [f for f, result in important_features_drift.get('features', {}).items() 
                                   if result.get('drift_detected', False)]
                self.logger.warning(f"Drift detected in important features: {', '.join(important_drifted)}")
                
            self.logger.warning("Please retrain the model on the new data")
        else:
            self.logger.info("No significant drift detected, model retraining not necessary")
        
        return retraining_needed

    def run_drift_detection(self) -> bool:
        """Run the complete drift detection pipeline.
        
        Returns:
            True if retraining is recommended, False otherwise
        """
        try:
            # Load data
            reference_data, current_data = self.load_data()
            
            # Detect drift
            drift_results = self.detect_drift(reference_data, current_data)
            
            # Check results and recommend retraining if needed
            retraining_recommended = self.check_drift_and_recommend(drift_results)
            
            return retraining_recommended
            
        except Exception as e:
            self.logger.error(f"Error during drift detection: {e}")
            self.logger.error(f"Stack trace: {traceback.format_exc()}")
            return False

def list_available_datasets():
    """List all available datasets for drift detection."""
    print("Available datasets for drift detection:")
    for dataset in AVAILABLE_DATASETS:
        print(f"  - {dataset}")
    print("\nUsage example:")
    print("  python drift_pipeline.py --dataset dia_eng_data")
    print("  python drift_pipeline.py --dataset syn_eng_data_drift")

def main() -> int:
    """Main entry point for the drift detection pipeline."""
    parser = argparse.ArgumentParser(description='MediWatch Drift Detection Pipeline')
    parser.add_argument('--reference-dir', type=str, default='output/features',
                       help='Directory containing reference data files')
    parser.add_argument('--current-dir', type=str, default='output/features',
                       help='Directory containing current data files')
    parser.add_argument('--output-dir', type=str, default='output/drift',
                       help='Directory to save drift detection results')
    parser.add_argument('--dataset', type=str, default='dia_eng_data',
                       help='Dataset name to use (one of: dia_eng_data, dia_eng_data_drift, syn_eng_data, syn_eng_data_drift)')
    parser.add_argument('--binary-classification', '-bc', action='store_true',
                       help='Use binary classification')
    parser.add_argument('--drift-threshold', type=float, default=0.05,
                       help='P-value threshold for drift detection')
    parser.add_argument('--feature-importance-threshold', type=float, default=0.1,
                       help='Threshold for important feature selection')
    parser.add_argument('--list-datasets', action='store_true',
                       help='List available datasets and exit')
    args = parser.parse_args()
    
    # Handle dataset listing request
    if args.list_datasets:
        list_available_datasets()
        return 0
    
    # Check if the specified dataset is in the known list
    if args.dataset not in AVAILABLE_DATASETS:
        print(f"Warning: '{args.dataset}' is not in the list of known datasets.")
        print(f"Known datasets are: {', '.join(AVAILABLE_DATASETS)}")
        print("Continuing anyway, but check if the dataset name is correct.")
    
    try:
        # Create drift detection pipeline
        pipeline = DriftPipeline(
            reference_data_dir=args.reference_dir,
            current_data_dir=args.current_dir,
            output_dir=args.output_dir,
            dataset=args.dataset,
            binary_classification=args.binary_classification,
            drift_threshold=args.drift_threshold,
            feature_importance_threshold=args.feature_importance_threshold
        )
        
        # Run drift detection
        retraining_recommended = pipeline.run_drift_detection()
        
        pipeline.logger.info("Drift detection completed successfully")
        return 0 if not retraining_recommended else 2  # Return code 2 indicates drift detected
        
    except Exception as e:
        print(f"Error in drift detection pipeline: {e}")
        return 1

if __name__ == '__main__':
    sys.exit(main()) 