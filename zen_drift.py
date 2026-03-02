#!/usr/bin/env python3
"""
MediWatch ZenML Pipeline - Drift Detection

Focused pipeline that loads the model trained on dia_eng_data and runs inference
on dia_eng_data_drift to detect and report data drift.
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
from typing import Dict, List, Optional

# Import utilities
from utils import setup_logger, create_output_directories
from constants import DATA_DIR, LOGS_DIR, FEATURES_DIR, TRAINING_DIR, INFERENCE_DIR, configure_zenml_logging

# Configure logging to suppress verbose ZenML output
configure_zenml_logging()

# Import ZenML components
from zenml import pipeline, step

# Import pipeline modules with their original function names
from data_eng_pipeline import run_pipeline as data_eng_main
from inference_pipeline import main as inference_main

# Configure logging with thread-safe setup
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Reduce TensorFlow verbosity

def setup_drift_logger():
    """Set up a thread-safe logger for drift pipeline."""
    # Configure external loggers to reduce verbosity
    logging.getLogger('zenml').setLevel(logging.ERROR)  # Set ZenML to ERROR level (more strict)
    logging.getLogger('urllib3').setLevel(logging.ERROR)  # Set urllib3 to ERROR level
    logging.getLogger('matplotlib').setLevel(logging.ERROR)  # Suppress matplotlib output
    
    # Get our logger
    logger = setup_logger(__name__, None, 'zen_drift')
    
    # Override log level for our logger to ensure important messages are shown
    logger.setLevel(logging.INFO)
    
    return logger

logger = setup_drift_logger()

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
def create_drift_data_step(input_data_path: str) -> str:
    """Create drift data from the input data.
    
    Args:
        input_data_path: Path to the input data
        
    Returns:
        Path to the drift data
    """
    logger.info(f"Executing step: Create Drift Data from {input_data_path}")
    
    # Create directory structure for data pipeline
    create_output_directories()
    
    # Define the output path for drift data
    drift_data_path = Path(DATA_DIR) / "dia_eng_data_drift.csv"
    
    # Run the data engineering pipeline with drift generation
    result = data_eng_main(
        input_file=input_data_path,  # Use the input data
        output_file=str(drift_data_path),  # Save drift data to a new file
        skip_engineer=True,  # Skip redundant engineering since input is already engineered
        binary_classification=True,
        skip_drift=False  # Generate drift data
    )
    
    if result != 0:
        raise RuntimeError("Drift data creation step failed")
    
    # Return the path to the drift data
    logger.info(f"Drift data created at: {drift_data_path}")
    return str(drift_data_path)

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
        
        # Import feature_pipeline main function only when needed to avoid circular imports
        from feature_pipeline import main as feature_main
        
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
def find_model_step() -> str:
    """Find the best model for dia_eng_data.
    
    Returns:
        Path to the best model
    """
    logger.info("Executing step: Find best model for dia_eng_data")
    
    # Create directory structure
    create_output_directories()
    
    # Look for the model in standard locations
    possible_model_paths = [
        # Standard expected locations
        Path(TRAINING_DIR) / "best_dia_eng_data_model.joblib",
        Path(TRAINING_DIR) / "dia_eng_data" / "best_model.joblib",
        Path(TRAINING_DIR) / "models" / "best_dia_eng_data_model.joblib",
        Path("output/models") / "best_dia_eng_data_model.joblib",
        # Search in various directories
        *list(Path(TRAINING_DIR).glob("**/*dia_eng_data*model*.joblib")),
        *list(Path("output").glob("**/*dia_eng_data*model*.joblib"))
    ]
    
    # Log which paths we're checking
    logger.info("Checking for model files in these locations:")
    for path in possible_model_paths:
        logger.info(f"  - {path}")
    
    # Find the first path that exists
    model_path = None
    for path in possible_model_paths:
        if path.exists():
            model_path = path
            logger.info(f"Found model file at: {model_path}")
            break
    
    if not model_path:
        raise FileNotFoundError("No model file found for dia_eng_data")
    
    # Return the path to the model
    return str(model_path)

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
        # Import pandas here to avoid import errors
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
            
            # Define all required features based on model metadata
            required_features = [
                'number_inpatient', 'total_visits', 'discharge_disposition_id',
                'time_in_hospital', 'age_numeric', 'number_diagnoses',
                'num_medications', 'labs_per_day', 'diabetesMed',
                'num_lab_procedures', 'number_emergency'
            ]
            
            # Add missing features with appropriate default values
            for feature in required_features:
                if feature not in df.columns:
                    logger.info(f"Adding missing feature to {split}: {feature}")
                    if feature == 'total_visits':
                        df[feature] = df.get('number_outpatient', 0) + df.get('number_emergency', 0) + df.get('number_inpatient', 0)
                    elif feature == 'age_numeric':
                        df[feature] = 50  # Default: middle age
                    elif feature == 'labs_per_day':
                        # Calculate from num_lab_procedures and time_in_hospital if available
                        if 'num_lab_procedures' in df.columns and 'time_in_hospital' in df.columns:
                            df[feature] = df['num_lab_procedures'] / (df['time_in_hospital'] + 1)  # +1 to avoid division by zero
                        else:
                            df[feature] = 0.5  # Default: average value
                    elif feature == 'num_lab_procedures':
                        # Try to get from original data or calculate from labs_per_day
                        if 'labs_per_day' in df.columns and 'time_in_hospital' in df.columns:
                            df[feature] = df['labs_per_day'] * (df['time_in_hospital'] + 1)
                        else:
                            df[feature] = 43  # Default: average value from training data
            
            # Ensure we only keep the required features in the correct order
            # Also keep target columns if they exist
            target_columns = ['less_than_30day', 'not_readmitted']
            final_columns = required_features.copy()
            for target_col in target_columns:
                if target_col in df.columns and target_col not in final_columns:
                    final_columns.append(target_col)
            
            # Select only the required columns
            df_aligned = df[final_columns]
            
            # Save the aligned data
            df_aligned.to_csv(output_file, index=False)
            logger.info(f"Saved aligned {split} data to {output_file} with {len(df_aligned.columns)} features")
    
    except Exception as e:
        logger.error(f"Error aligning features: {e}")
        logger.error(traceback.format_exc())
        raise
    
    logger.info(f"Features aligned successfully at {aligned_features_dir}")
    return str(aligned_features_dir)

@step
def drift_inference_step(model_path: str, drift_features_path: str) -> Dict:
    """Run inference on drift data using the trained model.
    
    Args:
        model_path: Path to the trained model
        drift_features_path: Path to the drift features
        
    Returns:
        Dictionary with drift inference results and metrics
    """
    logger.info(f"Executing step: Drift Inference using model from {model_path} and drift data from {drift_features_path}")
    
    # Create directory structure for inference pipeline
    create_output_directories()
    
    # Verify model exists
    if not os.path.exists(model_path):
        logger.error(f"Model not found at: {model_path}")
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Verify drift features path exists
    drift_features_dir = Path(drift_features_path)
    if not drift_features_dir.exists():
        logger.error(f"Drift features directory not found: {drift_features_dir}")
        raise FileNotFoundError(f"Drift features directory not found: {drift_features_dir}")
    
    # Save the original sys.argv
    original_argv = sys.argv.copy()
    
    try:
        # Extract the dataset name from the model filename
        model_filename = Path(model_path).name
        original_dataset_name = "dia_eng_data"  # Hardcoded for this specific pipeline
        
        # Get the drift dataset name from the path
        drift_dataset_name = drift_features_dir.name
        
        # Set up for inference
        features_parent_dir = drift_features_dir.parent
        model_dir = Path(model_path).parent
        
        # Ensure drift inference directory exists
        drift_inference_dir = Path(INFERENCE_DIR) / "drift"
        drift_inference_dir.mkdir(parents=True, exist_ok=True)
        
        # Set up the arguments for inference_pipeline.py
        sys.argv = [
            "inference_pipeline.py",
            "--data-dir", str(features_parent_dir),
            "--model-dir", str(model_dir),
            "--output-dir", str(drift_inference_dir),
            "--dataset", drift_dataset_name,
            "--model-dataset", original_dataset_name,
            "--binary-classification",
            "--skip-scaler-check"
        ]
        
        logger.info(f"Running inference_pipeline.py with args: {sys.argv}")
        
        # Call inference_pipeline.py's main function
        result = inference_main()
        
        # If that fails, try with the standard model location
        if result != 0:
            logger.error(f"Drift inference failed with exit code {result}")
            logger.info(f"Trying with standard model directory: output/models")
            
            sys.argv = [
                "inference_pipeline.py",
                "--data-dir", str(features_parent_dir),
                "--model-dir", "output/models",
                "--output-dir", str(drift_inference_dir),
                "--dataset", drift_dataset_name,
                "--model-dataset", original_dataset_name,
                "--binary-classification",
                "--skip-scaler-check"
            ]
            
            logger.info(f"Running inference_pipeline.py with args: {sys.argv}")
            result = inference_main()
        
        # The inference results are saved to the standard location
        drift_inference_results_path = drift_inference_dir / "results"
        
        # Check for drift by comparing metrics with the original model
        drift_metrics = {}
        if drift_inference_results_path.exists():
            # Try to load and analyze results
            try:
                # Check for metrics files
                metrics_files = list(drift_inference_results_path.glob("*_metrics.json"))
                
                if metrics_files:
                    # Load the first available metrics file
                    with open(metrics_files[0], 'r') as f:
                        drift_metrics = json.load(f)
                
                # Analyze drift and add to metrics
                drift_analysis = analyze_drift(drift_metrics)
                
                # Save the drift analysis
                with open(drift_inference_results_path / "drift_analysis.json", 'w') as f:
                    json.dump(drift_analysis, f, indent=2)
                
                # Combine metrics and analysis
                combined_results = {
                    "inference_metrics": drift_metrics,
                    "drift_analysis": drift_analysis,
                    "timestamp": datetime.now().isoformat()
                }
                
                # Return combined results
                return combined_results
                
            except Exception as e:
                logger.error(f"Error analyzing drift: {e}")
                logger.error(traceback.format_exc())
        
        # If we couldn't load or analyze results, return minimal output
        return {
            "error": "Could not analyze drift from inference results",
            "inference_path": str(drift_inference_results_path),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error in drift inference: {e}")
        logger.error(traceback.format_exc())
        return {
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }
    finally:
        # Restore original sys.argv
        sys.argv = original_argv

def analyze_drift(metrics: Dict) -> Dict:
    """Analyze the drift between original and drift data.
    
    Args:
        metrics: The metrics from the drift inference
        
    Returns:
        Dictionary with drift analysis results
    """
    # Extract relevant metrics
    accuracy = metrics.get("metrics", {}).get("accuracy", 0)
    f1_score = metrics.get("metrics", {}).get("f1_weighted", 0)
    
    # These thresholds would normally be calibrated based on domain knowledge
    # For demonstration, we'll use some reasonable values
    accuracy_threshold = 0.90
    f1_threshold = 0.85
    
    # Determine if there's significant drift
    accuracy_drift = accuracy < accuracy_threshold
    f1_drift = f1_score < f1_threshold
    
    # Calculate drift severity
    drift_severity = 0
    if accuracy_drift:
        drift_severity += ((accuracy_threshold - accuracy) / accuracy_threshold) * 5
    if f1_drift:
        drift_severity += ((f1_threshold - f1_score) / f1_threshold) * 5
    
    # Classification of drift severity
    if drift_severity == 0:
        drift_status = "No significant drift detected"
        action_needed = "Continue monitoring"
    elif drift_severity < 2:
        drift_status = "Minor drift detected"
        action_needed = "Monitor closely and consider retraining if drift increases"
    elif drift_severity < 4:
        drift_status = "Moderate drift detected"
        action_needed = "Retrain model with new data soon"
    else:
        drift_status = "Severe drift detected"
        action_needed = "Immediately retrain model with new data"
    
    # Return drift analysis
    return {
        "drift_detected": accuracy_drift or f1_drift,
        "drift_severity": float(drift_severity),
        "drift_status": drift_status,
        "action_needed": action_needed,
        "metrics_comparison": {
            "accuracy": {
                "value": float(accuracy),
                "threshold": accuracy_threshold,
                "drift_detected": accuracy_drift
            },
            "f1_score": {
                "value": float(f1_score),
                "threshold": f1_threshold,
                "drift_detected": f1_drift
            }
        },
        "analysis_timestamp": datetime.now().isoformat()
    }

def run_drift_pipeline(verbose: bool = False, use_cache: bool = True, input_data_path: Optional[str] = None):
    """Run the drift detection pipeline.
    
    Args:
        verbose: Whether to show verbose output
        use_cache: Whether to use ZenML caching
        input_data_path: Optional path to input data (if not provided, will use the default)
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
        # Define a dynamically configured pipeline
        @pipeline(name="MediWatch_Drift_Pipeline", enable_cache=USE_CACHING)
        def drift_pipeline():
            """Create a pipeline for drift detection."""
            logger.info("Starting MediWatch Drift Detection Pipeline")
            
            # Step 1: Create drift data
            if input_data_path:
                logger.info(f"Using provided input data: {input_data_path}")
                drift_data_loc = create_drift_data_step(input_data_path)
            else:
                # Use default data path
                default_data_path = str(DATA_DIR / "diabetic_data.csv")
                logger.info(f"Using default data path: {default_data_path}")
                drift_data_loc = create_drift_data_step(default_data_path)
            
            # Step 2: Generate features from drift data
            drift_features_loc = generate_drift_features_step(drift_data_loc)
            
            # Step 3: Align features to match original model expectations
            aligned_features_loc = align_features_step(drift_features_loc)
            
            # Step 4: Find the best model for dia_eng_data
            model_path = find_model_step()
            
            # Step 5: Run inference on aligned drift data and analyze results
            drift_results = drift_inference_step(model_path, aligned_features_loc)
            
            return drift_results
        
        # Run the pipeline
        drift_pipeline()
        
        # Look for drift analysis results file
        drift_analysis_file = Path(INFERENCE_DIR) / "drift" / "results" / "drift_analysis.json"
        
        if drift_analysis_file.exists():
            try:
                with open(drift_analysis_file, 'r') as f:
                    analysis = json.load(f)
                
                logger.info("=" * 80)
                logger.info("DRIFT ANALYSIS RESULTS")
                logger.info("=" * 80)
                logger.info(f"Status: {analysis.get('drift_status', 'Unknown')}")
                logger.info(f"Severity: {analysis.get('drift_severity', 0):.2f}/10")
                logger.info(f"Action: {analysis.get('action_needed', 'Unknown')}")
                
                if "metrics_comparison" in analysis:
                    metrics = analysis["metrics_comparison"]
                    logger.info("Metrics:")
                    for name, details in metrics.items():
                        drift_status = "DRIFT DETECTED" if details.get("drift_detected") else "OK"
                        logger.info(f"  - {name}: {details.get('value', 0):.4f} (Threshold: {details.get('threshold', 0):.4f}) - {drift_status}")
                
                logger.info("=" * 80)
                
                # Return the analysis for exit code decision
                return analysis
            except Exception as e:
                logger.error(f"Error reading drift analysis: {e}")
                logger.warning("Drift analysis file exists but couldn't be read")
        else:
            logger.warning("No drift analysis file found at: " + str(drift_analysis_file))
        
        # Return empty dict if no analysis was found
        return {}
        
    except Exception as e:
        logger.error(f"Drift pipeline failed: {e}")
        logger.error(traceback.format_exc())
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MediWatch Drift Detection Pipeline')
    parser.add_argument('--input-data', type=str, default=None,
                      help='Path to input data file (default: uses diabetic_data.csv)')
    parser.add_argument('--verbose', '-v', action='store_true',
                      help='Enable verbose output with detailed pipeline information')
    parser.add_argument('--no-cache', action='store_true',
                      help='Disable ZenML step caching (forces re-execution of all steps)')
    
    args = parser.parse_args()
    
    # Run the drift pipeline
    use_cache = not args.no_cache
    results = run_drift_pipeline(args.verbose, use_cache, args.input_data)
    
    if not results:
        sys.exit(1)
    
    # Exit with a status code based on drift severity
    if results and results.get("drift_detected", False):
        # Exit with a non-zero code if drift is detected
        sys.exit(2)
    else:
        # Exit normally if no drift is detected
        sys.exit(0) 