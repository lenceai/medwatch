# Pipeline Architecture

## Key Components

1. **Data Download**: Acquires diabetic patient dataset
2. **Data Processing**: Cleans and prepares raw medical data
3. **Feature Generation**: Creates features from processed data
4. **Model Training**: Uses binary classification with SMOTE for imbalanced data
5. **Inference**: Applies model to new data for predictions
6. **Drift Detection**: Monitors model performance over time

## Technology Stack

* **ZenML**: Pipeline orchestration framework
* **scikit-learn**: ML algorithms and preprocessing
* **Evidently**: Data drift detection and analysis
* **Joblib**: Model serialization and storage 