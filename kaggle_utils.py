import os
from pathlib import Path
import logging
from kaggle.api.kaggle_api_extended import KaggleApi

logger = logging.getLogger(__name__)

class KaggleHandler:
    def __init__(self):
        self.api = KaggleApi()
        self.api.authenticate()
        
        # Create data directory if it doesn't exist
        self.data_dir = Path('data')
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download_dataset(self, dataset_name='uciml/diabetes-dataset', filename='diabetes.csv'):
        """Download a dataset from Kaggle."""
        try:
            local_path = self.data_dir / filename
            if not local_path.exists():
                logger.info(f"Downloading {filename} from Kaggle dataset {dataset_name}")
                print(f"Dataset URL: https://www.kaggle.com/datasets/{dataset_name}")
                
                try:
                    self.api.dataset_download_file(
                        dataset_name,
                        filename,
                        path=str(self.data_dir)
                    )
                    logger.info(f"Successfully downloaded {filename} to {local_path}")
                except Exception as api_error:
                    logger.error(f"API Error: {str(api_error)}")
                    logger.info("Please make sure you:")
                    logger.info("1. Have accepted the dataset rules on Kaggle")
                    logger.info("2. Have verified your Kaggle account email")
                    logger.info("3. Have the correct permissions to access this dataset")
                    raise
            else:
                logger.info(f"File {filename} already exists in {local_path}")
            return str(local_path)
        except Exception as e:
            logger.error(f"Failed to download {filename} from Kaggle: {str(e)}")
            raise 