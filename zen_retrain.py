#!/usr/bin/env python3
"""
MediWatch ZenML Pipeline - Retrain Pipeline

Focused pipeline that trains a new model on dia_eng_data_drift dataset and runs inference
with the new model.
"""

import os
import sys
import logging
import argparse
import shutil
from datetime import datetime
from pathlib import Path
import json
import traceback
from typing import Dict, List, Optional, Any

# Import utilities
from utils import setup_logger, create_output_directories
from constants import DATA_DIR, LOGS_DIR, FEATURES_DIR, TRAINING_DIR, INFERENCE_DIR, configure_zenml_logging

# Configure logging to suppress verbose ZenML output
configure_zenml_logging()

# Import ZenML components
from zenml import pipeline, step

# Import pipeline modules with their original function names
from feature_pipeline import main as feature_main
from training_pipeline import main as training_main
from inference_pipeline import main as inference_main

# Configure logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Reduce TensorFlow verbosity
logging.getLogger('zenml').setLevel(logging.ERROR)  # Set ZenML to ERROR level (more strict)
logging.getLogger('urllib3').setLevel(logging.ERROR)  # Set urllib3 to ERROR level
logging.getLogger('matplotlib').setLevel(logging.ERROR)  # Suppress matplotlib output
logger = setup_logger(__name__, None, 'zen_retrain')

# Override log level for our logger to ensure important messages are shown
logger.setLevel(logging.INFO)

# Global variable to control caching - will be set based on command line args
USE_CACHING = True

def configure_caching(enable: bool):
    """Configure caching and log the status.
    
    Args:
        enable: Whether step caching is enabled
    """
    global USE_CACHING
    USE_CACHING = enable
    logger.info(f"Pipeline caching {'enabled' if enable else 'disabled'}")

@step
def generate_drift_features_step(drift_data_path: str) -> str:
    """Generate features from the drift data.
    
    Args:
        drift_data_path: Path to the drift data
        
    Returns:
        Path to the generated drift features
    """
    logger.info(f"Executing step: Generate Drift Features from {drift_data_path}")
    
    # Create directory structure for feature pipeline
    create_output_directories()
    
    # Save the original sys.argv
    original_argv = sys.argv.copy()
    
    try:
        # Set up the arguments for feature_pipeline.py
        sys.argv = [
            "feature_pipeline.py",
            "--diabetic-data", drift_data_path,
            "--datasets", "diabetic",  # Process only the diabetic dataset
            "--binary-classification"
        ]
        
        # Call feature_pipeline.py's main function
        result = feature_main()
        
        if result != 0:
            raise RuntimeError(f"Drift feature pipeline failed with exit code {result}")
        
        # The output of the feature pipeline will be in FEATURES_DIR/dia_eng_data_drift
        drift_features_path = Path(FEATURES_DIR) / "dia_eng_data_drift"
        
        # Verify the features were generated
        if not drift_features_path.exists():
            possible_paths = list(Path(FEATURES_DIR).glob("**/*drift*"))
            if possible_paths:
                drift_features_path = possible_paths[0]
                logger.info(f"Found drift features at alternative location: {drift_features_path}")
            else:
                raise FileNotFoundError(f"Drift features not found at {drift_features_path}")
        
        # Return the path to the generated drift features
        logger.info(f"Drift features generated at: {drift_features_path}")
        return str(drift_features_path)
    except Exception as e:
        logger.error(f"Error in drift feature generation: {e}")
        raise
    finally:
        # Restore original sys.argv
        sys.argv = original_argv

@step
def align_features_step(drift_features_path: str) -> str:
    """Align drift features with the original model's expected features.
    
    Args:
        drift_features_path: Path to the drift features directory
        
    Returns:
        Path to the aligned features directory
    """
    logger.info(f"Executing step: Align Features for {drift_features_path}")
    
    # Create directory for aligned features
    aligned_features_dir = Path(FEATURES_DIR) / "dia_eng_data_drift_aligned"
    aligned_features_dir.mkdir(parents=True, exist_ok=True)
    
    # Check for missing features
    drift_features_dir = Path(drift_features_path)
    splits = ["train", "test", "validation"]
    
    try:
        import pandas as pd
        
        for split in splits:
            input_file = drift_features_dir / f"{split}.csv"
            output_file = aligned_features_dir / f"{split}.csv"
            
            if not input_file.exists():
                logger.error(f"Input file not found: {input_file}")
                continue
            
            # Read the data
            df = pd.read_csv(input_file)
            logger.info(f"Read {split} data with {len(df)} samples and {len(df.columns)} features")
            
            # Add missing features with default values
            missing_features = ['total_visits', 'age_numeric', 'labs_per_day']
            for feature in missing_features:
                if feature not in df.columns:
                    logger.info(f"Adding missing feature to {split}: {feature}")
                    if feature == 'total_visits':
                        df[feature] = 1  # Default: 1 visit
                    elif feature == 'age_numeric':
                        df[feature] = 50  # Default: middle age
                    elif feature == 'labs_per_day':
                        df[feature] = 0.5  # Default: average value
            
            # Save the aligned data
            df.to_csv(output_file, index=False)
            logger.info(f"Saved aligned {split} data to {output_file}")
    
    except Exception as e:
        logger.error(f"Error aligning features: {e}")
        logger.error(traceback.format_exc())
        raise
    
    logger.info(f"Features aligned successfully at {aligned_features_dir}")
    return str(aligned_features_dir)

@step
def retrain_model_step(features_path: str) -> str:
    """Train a model on the drift data features.
    
    Args:
        features_path: Path to the generated drift features
        
    Returns:
        Path to the trained model
    """
    logger.info(f"Executing step: Retrain Model using features from {features_path}")
    
    # Create directory structure for training
    create_output_directories()
    
    # Create training model directory if it doesn't exist
    training_model_dir = Path(TRAINING_DIR)
    training_model_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Training model directory: {training_model_dir}")
    
    # Save the original sys.argv
    original_argv = sys.argv.copy()
    
    try:
        # The features_path should be the directory containing the feature files (train.csv, etc.)
        features_dir = Path(features_path)
        
        # Get the dataset name from the features directory name
        dataset_name = features_dir.name
        
        # Verify if the expected files exist in this directory
        expected_files = ["train.csv", "test.csv", "validation.csv"]
        files_exist = all((features_dir / file).exists() for file in expected_files)
        
        if not files_exist:
            raise FileNotFoundError(f"Required files missing in {features_dir}")
        
        # Set the parent directory of the features directory as data_dir
        features_parent_dir = features_dir.parent
        logger.info(f"Feature files located at: {features_dir}")
        logger.info(f"Setting data_dir to features parent: {features_parent_dir}")
        logger.info(f"Using dataset name: {dataset_name}")
        
        # Set up the arguments for training_pipeline.py
        sys.argv = [
            "training_pipeline.py",
            "--data-dir", str(features_parent_dir),  # Point to the features directory
            "--output-dir", str(training_model_dir),  # Set output directory
            "--dataset", dataset_name,
            "--binary-classification",
            "--use-smote",  # Use SMOTE for balanced training
            "--n-trials", "10",  # Use more trials for better optimization
            "--fast"  # Use fast mode to speed up training
        ]
        
        # Call training_pipeline.py's main function
        result = training_main()
        
        if result != 0:
            raise RuntimeError(f"Training pipeline failed with exit code {result}")
        
        # Look for the trained model
        possible_model_paths = [
            # Standard expected location for this dataset
            training_model_dir / f"best_{dataset_name}_model.joblib",
            # Dataset-specific subdirectory
            training_model_dir / dataset_name / f"best_model.joblib",
            # Alternative naming conventions
            training_model_dir / f"{dataset_name}_best_model.joblib",
            # Check any joblib file in the training_model_dir
            *list(training_model_dir.glob(f"*{dataset_name}*.joblib"))
        ]
        
        # Find the first path that exists
        model_path = None
        for path in possible_model_paths:
            if path.exists():
                model_path = path
                logger.info(f"Found model file at: {model_path}")
                break
        
        if not model_path:
            raise FileNotFoundError(f"No model file found after training")
        
        # Return the path to the trained model
        return str(model_path)
    except Exception as e:
        logger.error(f"Error in model training: {e}")
        raise
    finally:
        # Restore original sys.argv
        sys.argv = original_argv

@step
def inference_with_retrained_model_step(model_path: str, features_path: str) -> str:
    """Run inference using the retrained model.
    
    Args:
        model_path: Path to the retrained model
        features_path: Path to the features for inference
        
    Returns:
        Path to the inference results directory
    """
    logger.info(f"Executing step: Inference using retrained model from {model_path}")
    
    # Create directory structure for inference pipeline
    create_output_directories()
    
    # Ensure inference directory exists and is clean for new inference results
    inference_dir = Path(INFERENCE_DIR) / "retrained"
    inference_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the original sys.argv
    original_argv = sys.argv.copy()
    
    try:
        # Verify inference data path exists
        features_dir = Path(features_path)
        if not features_dir.exists():
            raise FileNotFoundError(f"Features directory not found: {features_dir}")
        
        # Get the dataset name from the features directory name
        dataset_name = features_dir.name
        
        # Get the parent directory of the features directory for data_dir arg
        features_parent_dir = features_dir.parent
        
        # Get model directory (parent of model file)
        model_dir = Path(model_path).parent
        
        # Set up the arguments for inference_pipeline.py
        sys.argv = [
            "inference_pipeline.py",
            "--data-dir", str(features_parent_dir),  # Convert Path to string
            "--model-dir", str(model_dir),  # Convert Path to string
            "--output-dir", str(inference_dir),  # Convert Path to string
            "--dataset", dataset_name,  # Use the basename (usually dia_eng_data_drift)
            "--binary-classification",
            "--skip-scaler-check"
        ]
        
        logger.info(f"Running inference_pipeline.py with args: {sys.argv}")
        
        # Call inference_pipeline.py's main function
        result = inference_main()
        
        if result != 0:
            raise RuntimeError(f"Inference failed with exit code {result}")
        
        # Try to load and return metrics
        metrics = {}
        metrics_files = list(inference_dir.glob("**/*detailed_metrics.json"))
        if metrics_files:
            try:
                with open(metrics_files[0], 'r') as f:
                    metrics = json.load(f)
                logger.info("Loaded metrics from inference results")
            except Exception as e:
                logger.error(f"Error loading metrics: {e}")
        
        # Return the inference directory path as string
        return str(inference_dir)
    except Exception as e:
        logger.error(f"Error in inference: {e}")
        logger.error(traceback.format_exc())
        # Even in case of error, return the inference directory
        return str(inference_dir)
    finally:
        # Restore original sys.argv
        sys.argv = original_argv

@step
def compare_models_step(original_inference_path: str, retrained_inference_path: str) -> Dict[str, Any]:
    """Compare the original model with the retrained model.
    
    Args:
        original_inference_path: Path to the original model inference results
        retrained_inference_path: Path to the retrained model inference results
        
    Returns:
        Dictionary with comparison results
    """
    logger.info(f"Executing step: Compare Models")
    
    # Create an output directory for comparison results
    comparison_dir = Path(INFERENCE_DIR) / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Load original metrics
        original_metrics = {}
        original_metrics_files = list(Path(original_inference_path).glob("**/*detailed_metrics.json"))
        logger.info(f"Looking for original metrics in: {original_inference_path}")
        logger.info(f"Found {len(original_metrics_files)} original metrics files: {[f.name for f in original_metrics_files]}")
        
        if original_metrics_files:
            try:
                with open(original_metrics_files[0], 'r') as f:
                    original_metrics = json.load(f)
                logger.info(f"Loaded original model metrics: {original_metrics}")
            except Exception as e:
                logger.error(f"Error loading original metrics: {e}")
                logger.error(traceback.format_exc())
        else:
            logger.warning("No original metrics files found")
        
        # Load retrained metrics
        retrained_metrics = {}
        retrained_metrics_files = list(Path(retrained_inference_path).glob("**/*detailed_metrics.json"))
        logger.info(f"Looking for retrained metrics in: {retrained_inference_path}")
        logger.info(f"Found {len(retrained_metrics_files)} retrained metrics files: {[f.name for f in retrained_metrics_files]}")
        
        if retrained_metrics_files:
            try:
                with open(retrained_metrics_files[0], 'r') as f:
                    retrained_metrics = json.load(f)
                logger.info(f"Loaded retrained model metrics: {retrained_metrics}")
            except Exception as e:
                logger.error(f"Error loading retrained metrics: {e}")
                logger.error(traceback.format_exc())
        else:
            logger.warning("No retrained metrics files found")
        
        # Extract key metrics with better fallback logic
        logger.info(f"Extracting metrics from original: {original_metrics}")
        logger.info(f"Extracting metrics from retrained: {retrained_metrics}")
        
        # Try different possible metric structures
        original_accuracy = (
            original_metrics.get("metrics", {}).get("default_accuracy") or
            original_metrics.get("metrics", {}).get("accuracy") or
            original_metrics.get("accuracy") or
            original_metrics.get("test", {}).get("accuracy") or
            0
        )
        retrained_accuracy = (
            retrained_metrics.get("metrics", {}).get("default_accuracy") or
            retrained_metrics.get("metrics", {}).get("accuracy") or
            retrained_metrics.get("accuracy") or
            retrained_metrics.get("test", {}).get("accuracy") or
            0
        )
        
        original_f1 = (
            original_metrics.get("metrics", {}).get("default_f1_weighted") or
            original_metrics.get("metrics", {}).get("f1_weighted") or
            original_metrics.get("f1_weighted") or
            original_metrics.get("test", {}).get("f1_weighted") or
            original_metrics.get("metrics", {}).get("f1") or
            original_metrics.get("f1") or
            0
        )
        retrained_f1 = (
            retrained_metrics.get("metrics", {}).get("default_f1_weighted") or
            retrained_metrics.get("metrics", {}).get("f1_weighted") or
            retrained_metrics.get("f1_weighted") or
            retrained_metrics.get("test", {}).get("f1_weighted") or
            retrained_metrics.get("metrics", {}).get("f1") or
            retrained_metrics.get("f1") or
            0
        )
        
        logger.info(f"Extracted metrics - Original: accuracy={original_accuracy}, f1={original_f1}")
        logger.info(f"Extracted metrics - Retrained: accuracy={retrained_accuracy}, f1={retrained_f1}")
        
        # Calculate improvement percentages
        accuracy_improvement = ((retrained_accuracy - original_accuracy) / max(original_accuracy, 0.001)) * 100
        f1_improvement = ((retrained_f1 - original_f1) / max(original_f1, 0.001)) * 100
        
        # Create comparison results
        comparison_results = {
            "original_model": {
                "accuracy": float(original_accuracy),
                "f1_weighted": float(original_f1)
            },
            "retrained_model": {
                "accuracy": float(retrained_accuracy),
                "f1_weighted": float(retrained_f1)
            },
            "improvement": {
                "accuracy": float(accuracy_improvement),
                "f1_weighted": float(f1_improvement)
            },
            "recommendation": "Use retrained model" if accuracy_improvement > 0 else "Keep original model",
            "timestamp": datetime.now().isoformat()
        }
        
        # Save comparison results
        comparison_file = comparison_dir / "model_comparison.json"
        with open(comparison_file, 'w') as f:
            json.dump(comparison_results, f, indent=2)
        logger.info(f"Saved comparison results to {comparison_file}")
        
        return comparison_results
    except Exception as e:
        logger.error(f"Error comparing models: {e}")
        logger.error(traceback.format_exc())
        return {
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

def run_retrain_pipeline(verbose: bool = False, use_cache: bool = True, drift_data_path: Optional[str] = None):
    """Run the model retraining pipeline.
    
    Args:
        verbose: Whether to show verbose output
        use_cache: Whether to use ZenML caching
        drift_data_path: Optional path to drift data (if not provided, will use the default)
    """
    # Configure global caching setting
    global USE_CACHING
    USE_CACHING = use_cache
    logger.info(f"Pipeline caching {'enabled' if use_cache else 'disabled'}")
    
    # Set up logging level based on verbose flag
    if verbose:
        logger.setLevel(logging.DEBUG)
        # Even in verbose mode, keep ZenML at WARNING to avoid excessive output
        logging.getLogger('zenml').setLevel(logging.WARNING)
    else:
        # Keep our logger at INFO but restrict ZenML completely
        logging.getLogger('zenml').setLevel(logging.CRITICAL)
    
    # Create base directories
    create_output_directories()
    
    try:
        # Define the retrain pipeline
        @pipeline(name="MediWatch_Retrain_Pipeline", enable_cache=USE_CACHING)
        def retrain_pipeline():
            """Create a pipeline for retraining the model on drift data."""
            logger.info("Starting MediWatch Model Retraining Pipeline")
            
            # Step 1: Get the drift data path
            if drift_data_path:
                drift_data_loc = drift_data_path
                logger.info(f"Using provided drift data: {drift_data_loc}")
            else:
                # Use default drift data path
                drift_data_loc = str(DATA_DIR / "dia_eng_data_drift.csv")
                logger.info(f"Using default drift data path: {drift_data_loc}")
            
            # Step 2: Generate features from drift data
            drift_features_loc = generate_drift_features_step(drift_data_loc)
            
            # Step 3: Align features to match original model expectations
            aligned_features_loc = align_features_step(drift_features_loc)
            
            # Step 4: Retrain model on aligned drift data
            retrained_model_loc = retrain_model_step(aligned_features_loc)
            
            # Step 5: Run inference with the retrained model on aligned drift data
            retrained_inference_results = inference_with_retrained_model_step(retrained_model_loc, aligned_features_loc)
            
            # Step 7: Compare original and retrained models (after both have been evaluated)
            # The original inference results should be available from the drift pipeline
            original_inference_dir = Path(INFERENCE_DIR) / "drift"
            
            compare_models_step(
                original_inference_path=str(original_inference_dir), 
                retrained_inference_path=retrained_inference_results
            )

        # Run the pipeline
        run = retrain_pipeline()

        logger.info("=" * 80)
        logger.info("MODEL RETRAINING COMPLETED")
        logger.info("=" * 80)
        logger.info("Retraining process finished successfully.")
        logger.info("Model successfully saved to output directory")
        logger.info("=" * 80)

        # Only show detailed run info in verbose mode
        if verbose:
            logger.info(f"Pipeline run details: {run}")
        
        return True
        
    except Exception as e:
        logger.error(f"Retrain pipeline failed: {e}")
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MediWatch Model Retraining Pipeline')
    parser.add_argument('--drift-data', type=str, default=None,
                      help='Path to drift data file (default: uses output/data/dia_eng_data_drift.csv)')
    parser.add_argument('--verbose', '-v', action='store_true',
                      help='Enable verbose output with detailed pipeline information')
    parser.add_argument('--no-cache', action='store_true',
                      help='Disable ZenML step caching (forces re-execution of all steps)')
    
    args = parser.parse_args()
    
    # Run the retraining pipeline
    use_cache = not args.no_cache
    pipeline_successful = run_retrain_pipeline(args.verbose, use_cache, args.drift_data)
    
    if not pipeline_successful:
        sys.exit(1)
    
    # Check comparison file for recommendation
    comparison_file = Path(INFERENCE_DIR) / "comparison" / "model_comparison.json"
    if comparison_file.exists():
        try:
            with open(comparison_file, 'r') as f:
                comparison = json.load(f)

            logger.info("=" * 80)
            logger.info("MODEL COMPARISON RESULTS")
            logger.info("=" * 80)
            
            # Original model metrics
            original = comparison.get("original_model", {})
            logger.info(f"Original Model Metrics:")
            logger.info(f"  - Accuracy: {original.get('accuracy', 0):.4f}")
            logger.info(f"  - F1 Score: {original.get('f1_weighted', 0):.4f}")
            
            # Retrained model metrics
            retrained = comparison.get("retrained_model", {})
            logger.info(f"\nRetrained Model Metrics:")
            logger.info(f"  - Accuracy: {retrained.get('accuracy', 0):.4f}")
            logger.info(f"  - F1 Score: {retrained.get('f1_weighted', 0):.4f}")
            
            # Improvement
            improvement = comparison.get("improvement", {})
            logger.info(f"\nImprovement:")
            accuracy_imp = improvement.get('accuracy', 0)
            f1_imp = improvement.get('f1_weighted', 0)
            logger.info(f"  - Accuracy: {accuracy_imp:.2f}% {'improvement' if accuracy_imp > 0 else 'decrease'}")
            logger.info(f"  - F1 Score: {f1_imp:.2f}% {'improvement' if f1_imp > 0 else 'decrease'}")
            
            # Recommendation
            logger.info(f"\nRecommendation: {comparison.get('recommendation', 'Unknown')}")
            logger.info("=" * 80)

            if comparison.get("recommendation") == "Use retrained model":
                # Exit with code 0 if retrained model is recommended
                sys.exit(0)
            else:
                # Exit with code 1 if keeping original model is recommended
                sys.exit(1)
        except Exception as e:
            logger.error(f"Error reading comparison file: {e}")
            sys.exit(1)
    else:
        logger.warning("Comparison file not found, cannot determine which model is better.")
        # Default to success if no comparison file exists
        sys.exit(0) 