import os
import json
import shutil
from pathlib import Path

def setup_kaggle_credentials(kaggle_json_path):
    """
    Set up Kaggle credentials from a kaggle.json file.
    
    Args:
        kaggle_json_path: Path to your downloaded kaggle.json file
    """
    # Determine the correct Kaggle directory based on OS
    if os.name == 'nt':  # Windows
        kaggle_dir = Path.home() / '.kaggle'
    else:  # Linux/Mac
        kaggle_dir = Path.home() / '.config' / 'kaggle'
    
    # Create .kaggle directory if it doesn't exist
    kaggle_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy the kaggle.json file to the .kaggle directory
    target_path = kaggle_dir / 'kaggle.json'
    
    # Read and write the JSON file
    with open(kaggle_json_path) as source:
        credentials = json.load(source)
    
    with open(target_path, 'w') as target:
        json.dump(credentials, target)
    
    # Set appropriate permissions on Linux/Mac
    if os.name != 'nt':  # not Windows
        os.chmod(target_path, 0o600)
    
    print(f"Kaggle credentials have been set up in {target_path}")

if __name__ == "__main__":
    # Use the kaggle.json from the current directory if it exists
    current_dir_kaggle = Path(__file__).parent / 'kaggle.json'
    if current_dir_kaggle.exists():
        setup_kaggle_credentials(current_dir_kaggle)
        print("Found and used kaggle.json from current directory")
    else:
        print("Please provide path to kaggle.json file when running this script")
        print("Usage: python setup_kaggle.py path/to/kaggle.json")