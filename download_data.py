import logging
import os
import pandas as pd
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional
from datetime import datetime
from constants import DATA_DIR, LOGS_DIR

# Constants for data sources and paths
KAGGLE_DATASET = "brandao/diabetes"
DATASET_NAME = "diabetic_data.csv"
OUTPUT_DIR = Path("output/data")
# Determine the correct Kaggle directory based on OS
if os.name == 'nt':  # Windows
    KAGGLE_DIR = Path.home() / '.kaggle'
else:  # Linux/Mac
    KAGGLE_DIR = Path.home() / '.config' / 'kaggle'
KAGGLE_API_KEY = os.environ.get("KAGGLE_API_KEY")

# Create output directory if it doesn't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set up logging
logger = logging.getLogger(__name__)

def check_kaggle_api() -> bool:
    """Check if Kaggle API is installed and configured.
    
    This function verifies that the Kaggle CLI is available and properly
    configured with API credentials.
    
    Returns:
        bool: True if Kaggle API is available, False otherwise
    """
    logger.info("Checking Kaggle API setup...")
    
    # Check if kaggle command is available
    try:
        result = subprocess.run(
            ["kaggle", "--version"], 
            capture_output=True, 
            text=True, 
            check=False
        )
        if result.returncode != 0:
            logger.error("Kaggle CLI not found. Please install with: pip install kaggle")
            return False
        logger.info(f"Kaggle CLI version: {result.stdout.strip()}")
    except FileNotFoundError:
        logger.error("Kaggle CLI not found. Please install with: pip install kaggle")
        return False
    
    # Check if credentials are configured
    if not KAGGLE_DIR.exists():
        logger.error(f"Kaggle credentials directory not found: {KAGGLE_DIR}")
        return False
    
    kaggle_json = KAGGLE_DIR / "kaggle.json"
    if not kaggle_json.exists():
        logger.error(f"Kaggle credentials file not found: {kaggle_json}")
        logger.error("Please set up Kaggle API credentials")
        return False
    
    logger.info("Kaggle API is properly configured")
    return True

def download_from_kaggle(dataset: str, output_dir: Path) -> Optional[Path]:
    """Download a dataset from Kaggle.
    
    Args:
        dataset: Kaggle dataset identifier (username/dataset-name)
        output_dir: Directory to save the downloaded dataset
        
    Returns:
        Path to the downloaded dataset or None if download failed
    """
    logger.info(f"Downloading dataset {dataset} from Kaggle...")
    
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Download dataset using Kaggle CLI
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset, "-p", str(output_dir)],
            check=True,
            capture_output=True,
            text=True
        )
        logger.info(f"Dataset downloaded to {output_dir}")
        
        # Find the downloaded zip file
        zip_files = list(output_dir.glob("*.zip"))
        if not zip_files:
            logger.error("No zip file found after download")
            return None
        
        zip_path = zip_files[0]
        logger.info(f"Extracting {zip_path}...")
        
        # Extract the zip file
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
        
        # Find the extracted CSV file
        csv_files = list(output_dir.glob("*.csv"))
        if not csv_files:
            logger.error("No CSV file found after extraction")
            return None
        
        # Return the path to the first CSV file
        return csv_files[0]
    except subprocess.CalledProcessError as e:
        logger.error(f"Error downloading dataset: {e}")
        logger.error(f"Stdout: {e.stdout}")
        logger.error(f"Stderr: {e.stderr}")
        return None
    except Exception as e:
        logger.error(f"Error downloading or extracting dataset: {e}")
        return None

def download_diabetes_dataset() -> Optional[Path]:
    """Download the diabetes dataset.
    
    This function downloads the diabetes dataset from Kaggle or uses a local copy
    if available. It also performs basic validation on the downloaded data.
    
    Returns:
        Path to the downloaded dataset or None if download failed
    """
    # Check if dataset already exists
    output_path = OUTPUT_DIR / DATASET_NAME
    if output_path.exists():
        logger.info(f"Dataset already exists at {output_path}")
        
        # Validate the existing dataset
        try:
            df = pd.read_csv(output_path)
            logger.info(f"Loaded existing dataset with shape: {df.shape}")
            return output_path
        except Exception as e:
            logger.warning(f"Error loading existing dataset: {e}")
            logger.warning("Will attempt to download a fresh copy")
    
    # Check if Kaggle API is available
    if not check_kaggle_api():
        logger.error("Kaggle API not available. Cannot download dataset.")
        return None
    
    # Download the dataset
    downloaded_path = download_from_kaggle(KAGGLE_DATASET, OUTPUT_DIR)
    if downloaded_path is None:
        logger.error("Failed to download dataset")
        return None
    
    # Rename the downloaded file if needed
    if downloaded_path.name != DATASET_NAME:
        target_path = OUTPUT_DIR / DATASET_NAME
        downloaded_path.rename(target_path)
        downloaded_path = target_path
        logger.info(f"Renamed dataset to {downloaded_path}")
    
    # Validate the downloaded dataset
    try:
        df = pd.read_csv(downloaded_path)
        logger.info(f"Downloaded dataset with shape: {df.shape}")
        
        # Check if the dataset has the expected columns
        expected_columns = ["race", "gender", "age", "admission_type_id", "discharge_disposition_id", 
                           "admission_source_id", "time_in_hospital", "medical_specialty", 
                           "num_lab_procedures", "num_procedures", "num_medications", 
                           "number_outpatient", "number_emergency", "number_inpatient", 
                           "diag_1", "diag_2", "diag_3", "number_diagnoses", "max_glu_serum", 
                           "A1Cresult", "metformin", "repaglinide", "nateglinide", "chlorpropamide", 
                           "glimepiride", "acetohexamide", "glipizide", "glyburide", "tolbutamide", 
                           "pioglitazone", "rosiglitazone", "acarbose", "miglitol", "troglitazone", 
                           "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin", 
                           "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone", 
                           "metformin-pioglitazone", "change", "diabetesMed", "readmitted"]
        
        missing_columns = [col for col in expected_columns if col not in df.columns]
        if missing_columns:
            logger.warning(f"Dataset is missing expected columns: {missing_columns}")
        else:
            logger.info("Dataset has all expected columns")
        
        return downloaded_path
    except Exception as e:
        logger.error(f"Error validating downloaded dataset: {e}")
        return None

def main() -> int:
    """Main entry point for the download script.
    Returns:
        int: 0 if successful, 1 if failed
    """
    # Configure logger with both console and file handlers
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    # Clear existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    # File handler
    file_handler = logging.FileHandler(LOGS_DIR / 'download_data.log')
    file_handler.setLevel(logging.INFO)
    # Formatter
    fmt = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')
    console_handler.setFormatter(fmt)
    file_handler.setFormatter(fmt)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        # Call the real download function
        data_path = download_diabetes_dataset()
        if data_path is not None and data_path.exists():
            logger.info(f"Downloaded data to {data_path}")
            print(f"Downloaded data to {data_path}")
            return 0
        else:
            logger.error("Failed to download data.")
            print("Failed to download data. Check download_data.log for details.")
            return 1
    except Exception as e:
        logger.error(f"Failed to download data: {e}")
        print(f"Exception during download: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 