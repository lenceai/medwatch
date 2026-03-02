#!/usr/bin/env python3
"""
Data Engineering Pipeline

This module handles the data engineering tasks for the diabetic readmission prediction system.
It focuses on initial data loading, cleaning, and feature engineering before the feature selection
and model training steps.

The pipeline performs the following operations:
1. Load the raw diabetic data
2. Remove duplicate patient encounters, keeping the first one
3. Replace '?' with 'Unknown'
4. Drop columns with high missing values
5. Binarize medication columns (0 for 'No', 1 otherwise)
6. Create engineered features for better prediction performance
7. Save the engineered data to a new CSV file (dia_eng_data.csv)
8. Create a drift dataset with reduced number_inpatient values (dia_eng_data_drift.csv)

Usage:
    # Run the complete pipeline (creates all files)
    python data_eng_pipeline.py
    
    # Skip synthetic data generation
    python data_eng_pipeline.py --skip-synthetic
    
    # Skip comparison and visualization
    python data_eng_pipeline.py --skip-comparison
    
    # Generate synthetic datasets with a custom number of records
    python data_eng_pipeline.py --num-synthetic-records 300000
    
    # Create only the standard engineered dataset
    python data_eng_pipeline.py --skip-drift
    
    # Create only the drift dataset from existing engineered data
    python data_eng_pipeline.py --skip-engineer --reduce-inpatient 50
    
    # Specify custom file paths
    python data_eng_pipeline.py --input-file custom_input.csv --output-file custom_output.csv --drift-file custom_drift.csv
"""

import pandas as pd
import numpy as np
import logging
import argparse
import os
from pathlib import Path
from datetime import datetime
from typing import Union, Optional
import matplotlib.pyplot as plt
import seaborn as sns
import traceback
from constants import DATA_DIR, LOGS_DIR

# Set up logging with thread-safe configuration
LOGS_DIR.mkdir(parents=True, exist_ok=True)

def setup_logger():
    """Set up a thread-safe logger for data engineering pipeline."""
    logger = logging.getLogger(__name__)
    
    # Only configure if not already configured
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.setLevel(logging.INFO)
        logger.addHandler(console_handler)
        
        # File handler with proper locking - only add if not in a ZenML step
        import os
        if not os.environ.get('ZENML_STEP_CONTEXT'):
            try:
                file_handler = logging.FileHandler(
                    LOGS_DIR / f'data_eng_pipeline_{datetime.now():%Y%m%d_%H%M%S}.log'
                )
                file_handler.setFormatter(formatter)
                file_handler.setLevel(logging.INFO)
                logger.addHandler(file_handler)
            except Exception:
                # If file handler creation fails, continue with console only
                pass
        
        # Prevent propagation to avoid duplicate messages
        logger.propagate = False
    
    return logger

logger = setup_logger()

def load_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load the diabetic data from CSV file.
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        Loaded DataFrame
    """
    logger.info(f"Loading data from {file_path}")
    
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Successfully loaded data with {len(df)} rows and {len(df.columns)} columns")
        return df
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise

def remove_duplicate_patients(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate patient entries, keeping the first encounter.
    
    Args:
        df: DataFrame containing patient data with 'patient_nbr' column
        
    Returns:
        DataFrame with duplicate patients removed
    """
    logger.info("Removing duplicate patient encounters, keeping the first.")
    initial_rows = len(df)
    
    if 'patient_nbr' not in df.columns:
        logger.warning("Column 'patient_nbr' not found. Skipping duplicate removal.")
        return df
        
    result_df = df.drop_duplicates(subset='patient_nbr', keep='first')
    rows_removed = initial_rows - len(result_df)
    
    logger.info(f"Removed {rows_removed} duplicate patient encounters.")
    logger.info(f"Data size after duplicate removal: {len(result_df)} rows")
    return result_df

def replace_question_marks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace all '?' values with 'Unknown' across the entire dataset.
    
    Args:
        df: DataFrame containing the data
        
    Returns:
        DataFrame with '?' values replaced with 'Unknown'
    """
    logger.info("Replacing '?' values with 'Unknown' across the dataset")
    
    # Create a copy to avoid modifying the original DataFrame
    result_df = df.copy()
    
    # Count question marks before replacement
    question_mark_counts = {}
    for column in result_df.columns:
        # Ensure column is treated as string for comparison
        count = (result_df[column].astype(str) == '?').sum()
        if count > 0:
            question_mark_counts[column] = count
    
    if question_mark_counts:
        logger.info(f"Found '?' values in {len(question_mark_counts)} columns:")
        for column, count in sorted(question_mark_counts.items(), key=lambda item: item[1], reverse=True):
            percentage = (count / len(result_df)) * 100
            logger.info(f"  - {column}: {count} values ({percentage:.2f}%)")
    else:
        logger.info("No '?' values found in the dataset")
    
    # Replace '?' with 'Unknown' in all columns
    result_df = result_df.replace('?', 'Unknown')
    
    # Verify replacement
    remaining_question_marks = 0
    for column in result_df.columns:
        remaining_question_marks += (result_df[column].astype(str) == '?').sum()
    
    if remaining_question_marks == 0:
        logger.info("Successfully replaced all '?' values with 'Unknown'")
    else:
        logger.warning(f"There are still {remaining_question_marks} '?' values in the dataset")
    
    return result_df

def drop_high_missing_columns(df: pd.DataFrame, threshold: float = 0.4) -> pd.DataFrame:
    """
    Drop columns where the proportion of 'Unknown' values exceeds the threshold.
    
    Args:
        df: DataFrame after '?' replacement
        threshold: Proportion threshold (0.0 to 1.0) for dropping columns
        
    Returns:
        DataFrame with high-missing columns removed
    """
    logger.info(f"Dropping columns with more than {threshold*100:.0f}% 'Unknown' values")
    result_df = df.copy()
    cols_to_drop = []
    
    for col in result_df.columns:
        unknown_proportion = (result_df[col] == 'Unknown').mean()
        if unknown_proportion > threshold:
            cols_to_drop.append(col)
            logger.info(f"  - Dropping '{col}' ({unknown_proportion*100:.2f}% Unknown)")
            
    if cols_to_drop:
        result_df = result_df.drop(columns=cols_to_drop)
        logger.info(f"Dropped {len(cols_to_drop)} columns: {', '.join(cols_to_drop)}")
    else:
        logger.info("No columns exceeded the missing value threshold.")
        
    return result_df

def binarize_medications(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert medication columns to binary (0 for 'No', 1 otherwise).
    
    Args:
        df: DataFrame containing medication columns
        
    Returns:
        DataFrame with binarized medication columns
    """
    logger.info("Binarizing medication columns (0 for 'No', 1 otherwise)")
    result_df = df.copy()
    
    medicines = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 
                 'glimepiride', 'acetohexamide', 'glipizide', 'glyburide', 
                 'tolbutamide', 'pioglitazone', 'rosiglitazone', 'acarbose', 
                 'miglitol', 'troglitazone', 'tolazamide', 'insulin', 
                 'glyburide-metformin', 'glipizide-metformin', 
                 'glimepiride-pioglitazone', 'metformin-rosiglitazone', 
                 'metformin-pioglitazone']
                 
    binarized_count = 0
    for col in medicines:
        if col in result_df.columns:
            initial_dtype = result_df[col].dtype
            # Ensure 'Unknown' is handled correctly if present, map it to 1
            result_df[col] = result_df[col].apply(lambda x: 0 if x == 'No' else 1)
            # Check if dtype changed and log
            if result_df[col].dtype != initial_dtype:
                 binarized_count += 1
            logger.debug(f"Binarized column '{col}'")
            
    if binarized_count > 0:
        logger.info(f"Successfully binarized {binarized_count} medication columns.")
    else:
        logger.info("No medication columns found or binarized.")
        
    return result_df

def engineer_features(df: pd.DataFrame, binary_classification: bool = False) -> pd.DataFrame:
    """
    Create engineered features to improve model performance.
    
    Args:
        df: DataFrame containing the raw features
        binary_classification: Flag to handle binary classification
        
    Returns:
        DataFrame with additional engineered features
    """
    logger.info("Creating engineered features")
    
    # Create a copy to avoid modifying the original DataFrame
    engineered_df = df.copy()
    
    # Create readmission indicator features
    logger.info("Creating readmission indicator features")
    # Handle potential 'Unknown' values in readmitted column
    if 'readmitted' in engineered_df.columns:
        if binary_classification:
            # For binary classification, treat >30 as 'NO'
            engineered_df['less_than_30day'] = (engineered_df['readmitted'] == '<30').astype(int)
            engineered_df['not_readmitted'] = ((engineered_df['readmitted'] == 'NO') | (engineered_df['readmitted'] == '>30')).astype(int)
            logger.info("Created binary classification target columns (less_than_30day, not_readmitted)")
        else:
            # Original three-class classification
            engineered_df['less_than_30day'] = (engineered_df['readmitted'] == '<30').astype(int)
            engineered_df['more_than_30day'] = (engineered_df['readmitted'] == '>30').astype(int)
            engineered_df['not_readmitted'] = (engineered_df['readmitted'] == 'NO').astype(int)
            logger.info("Created three-class classification target columns")
    else:
        logger.warning("'readmitted' column not found, cannot create readmission indicators.")
        engineered_df['less_than_30day'] = 0
        if not binary_classification:
            engineered_df['more_than_30day'] = 0
        engineered_df['not_readmitted'] = 0
    
    # Fill missing values for numeric features used in engineering
    # Ensure columns exist before attempting to fill
    numeric_cols_for_eng = ['time_in_hospital', 'num_lab_procedures', 'number_outpatient', 
                            'number_emergency', 'number_inpatient']
    logger.info("Handling missing values (filling with 0) for feature engineering columns")
    for col in numeric_cols_for_eng:
        if col in engineered_df.columns:
            # Convert to numeric, coercing errors, then fillna
            engineered_df[col] = pd.to_numeric(engineered_df[col], errors='coerce').fillna(0)
        else:
             logger.warning(f"Column '{col}' not found for feature engineering fillna.")
             # Add the column with zeros if missing, to prevent downstream errors
             engineered_df[col] = 0
    
    # Create labs per day feature
    logger.info("Creating labs_per_day feature")
    # Ensure division by zero is handled
    engineered_df['labs_per_day'] = engineered_df['num_lab_procedures'] / (engineered_df['time_in_hospital'].replace(0, 1))
    
    # Create total visits feature
    logger.info("Creating total_visits feature")
    engineered_df['total_visits'] = (engineered_df['number_outpatient'] + 
                                    engineered_df['number_emergency'] + 
                                    engineered_df['number_inpatient'])
    
    # Log the created features
    new_features = ['less_than_30day', 'more_than_30day', 'not_readmitted', 
                    'labs_per_day', 'total_visits']
    # Filter to only features actually present in the DataFrame
    created_features = [f for f in new_features if f in engineered_df.columns]
    if created_features:
        logger.info(f"Created {len(created_features)} new engineered features: {', '.join(created_features)}")
    
    return engineered_df

def create_drift_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a drift dataset by significantly modifying multiple numeric features.
    This creates a more meaningful drift than just reducing number_inpatient values.
    
    Args:
        df: DataFrame containing the features to drift
        
    Returns:
        DataFrame with modified features to simulate data drift
    """
    logger.info("Creating drift dataset with significant feature modifications")
    
    # Create a copy to avoid modifying the original DataFrame
    result_df = df.copy()
    
    # List of numeric features to modify (adjust as needed based on your actual columns)
    numeric_features = [
        'number_inpatient', 'time_in_hospital', 'num_lab_procedures', 
        'number_outpatient', 'number_emergency', 'total_visits', 
        'num_medications', 'number_diagnoses'
    ]
    
    # Filter to only the features that actually exist in the DataFrame
    existing_features = [col for col in numeric_features if col in result_df.columns]
    
    if not existing_features:
        logger.warning("No numeric features found to modify. Drift dataset will be identical to original.")
        return result_df
    
    # Log the features we're going to modify
    logger.info(f"Modifying the following features to create drift: {existing_features}")
    
    # Save original statistics for logging
    original_stats = {col: {'mean': result_df[col].mean(), 'median': result_df[col].median()} 
                     for col in existing_features}
    
    # Apply different transformations to each feature
    for i, col in enumerate(existing_features):
        # Ensure the column is numeric
        result_df[col] = pd.to_numeric(result_df[col], errors='coerce').fillna(0)
        
        # Different transformation based on column index (variety of drift patterns)
        if i % 3 == 0:
            # Increase values by 50%
            result_df[col] = (result_df[col] * 1.5).round().astype(int)
            logger.info(f"Increased {col} values by 50%")
        elif i % 3 == 1:
            # Decrease values by 25%
            result_df[col] = (result_df[col] * 0.75).round().astype(int)
            logger.info(f"Decreased {col} values by 25%")
        else:
            # Apply a non-linear transformation: square the values (capped to avoid extreme outliers)
            result_df[col] = (result_df[col] ** 2).round().astype(int)
            # Cap values to prevent extreme outliers 
            cap_value = result_df[col].quantile(0.95) * 2
            result_df.loc[result_df[col] > cap_value, col] = cap_value
            logger.info(f"Applied quadratic transformation to {col} (with capping)")
        
        # If this is number_inpatient, also modify discharge_disposition_id to create concept drift
        if col == 'number_inpatient' and 'discharge_disposition_id' in result_df.columns:
            # Change 20% of discharge dispositions randomly to create concept drift
            mask = result_df.sample(frac=0.2, random_state=42).index
            unique_dispositions = result_df['discharge_disposition_id'].unique()
            result_df.loc[mask, 'discharge_disposition_id'] = np.random.choice(
                unique_dispositions, size=len(mask)
            )
            logger.info("Modified 20% of discharge_disposition_id values to create concept drift")
    
    # For categorical features, swap some values to create different patterns
    categorical_features = [
        'admission_type_id', 'discharge_disposition_id', 'admission_source_id', 
        'diag_1_category', 'diag_2_category', 'diag_3_category'
    ]
    
    existing_categorical = [col for col in categorical_features if col in result_df.columns]
    
    for col in existing_categorical:
        if col in result_df.columns:
            # Shuffle 15% of the values
            mask = result_df.sample(frac=0.15, random_state=42).index
            unique_values = result_df[col].dropna().unique()
            if len(unique_values) > 1:  # Only shuffle if we have multiple unique values
                result_df.loc[mask, col] = np.random.choice(unique_values, size=len(mask))
                logger.info(f"Shuffled 15% of {col} values")
    
    # Flip a small percentage of the target values to create concept drift
    target_cols = ['less_than_30day', 'not_readmitted']
    for col in target_cols:
        if col in result_df.columns:
            # Flip 5% of target values
            mask = result_df.sample(frac=0.05, random_state=42).index
            result_df.loc[mask, col] = 1 - result_df.loc[mask, col]
            logger.info(f"Flipped 5% of {col} values to create concept drift")
            
            # If the other target column exists, make sure it stays consistent
            other_col = 'not_readmitted' if col == 'less_than_30day' else 'less_than_30day'
            if other_col in result_df.columns:
                result_df.loc[mask, other_col] = 1 - result_df.loc[mask, other_col]
    
    # Log the new statistics for each numeric feature
    logger.info("Feature statistics before and after drift:")
    for col in existing_features:
        before_mean = original_stats[col]['mean']
        before_median = original_stats[col]['median']
        after_mean = result_df[col].mean()
        after_median = result_df[col].median()
        
        logger.info(f"  {col}: mean={before_mean:.2f}→{after_mean:.2f}, " +
                    f"median={before_median:.2f}→{after_median:.2f}")
    
    # Check if target distribution has changed
    for col in target_cols:
        if col in result_df.columns:
            original_prop = df[col].mean()
            new_prop = result_df[col].mean()
            logger.info(f"Target '{col}' distribution: {original_prop:.4f}→{new_prop:.4f}")
    
    return result_df

def save_data(df: pd.DataFrame, file_path: Union[str, Path]) -> None:
    """
    Save the engineered data to a CSV file.
    
    Args:
        df: DataFrame to save
        file_path: Path where to save the CSV file
    """
    logger.info(f"Saving data to {file_path}")
    
    # Create directory if it doesn't exist
    output_dir = Path(file_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    try:
        df.to_csv(file_path, index=False)
        logger.info(f"Successfully saved data with {len(df)} rows and {len(df.columns)} columns")
    except Exception as e:
        logger.error(f"Error saving data: {e}")
        raise

def group_icd9_into_categories(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group ICD-9 diagnosis codes into clinical categories.
    
    Categories:
    - circulatory: 390–459, 785
    - respiratory: 460–519, 786
    - digestive: 520–579, 787
    - diabetes: 250.xx
    - injury: 800–999
    - musculoskeletal: 710–739
    - genitourinary: 580–629, 788
    - neoplasms: 140–239
    - other: other
    
    Args:
        df: DataFrame containing the diagnosis columns
        
    Returns:
        DataFrame with additional categorized diagnosis columns
    """
    logger.info("Grouping ICD-9 diagnosis codes into clinical categories")
    
    # Create a copy to avoid modifying the original DataFrame
    result_df = df.copy()
    
    # Define the getICD9Group function
    def getICD9Group(val):
        # Ensure val is treated as string initially
        val_str = str(val)
        
        # Handle 'Unknown' or empty strings first
        if val_str == 'Unknown' or val_str == '':
            return 'other'
        
        # Handle 'E' and 'V' codes - map them to 'other'
        if val_str.startswith(('E', 'V')):
            return 'other'
            
        category = 'other' # Default category
        try:
            # Extract numeric part if it's a diabetes code like 250.xx
            if val_str.startswith('250.'):
                 num = 250
            else:
                # Try converting to float first, then int
                num = int(float(val_str))
            
            if (num >= 390 and num <= 459) or num == 785:
                category = 'circulatory'
            elif (num >= 460 and num <= 519) or num == 786:
                category = 'respiratory'
            elif (num >= 520 and num <= 579) or num == 787:
                category = 'digestive'
            elif num == 250: # Handles 250 and 250.xx
                category = 'diabetes'
            elif num >= 800 and num <= 999:
                category = 'injury'
            elif num >= 710 and num <= 739:
                category = 'musculoskeletal'
            elif (num >= 580 and num <= 629) or num == 788:
                category = 'genitourinary'
            elif num >= 140 and num <= 239:
                category = 'neoplasms'
            # 'other' is the default, no need for explicit else
        except ValueError:
            # If conversion fails (e.g., non-numeric after checks), it remains 'other'
             pass
             
        return category
    
    # Apply the function to the diagnosis columns
    diag_cols_to_process = ['diag_1', 'diag_2', 'diag_3']
    created_cols = []
    for diag_col in diag_cols_to_process:
        if diag_col in result_df.columns:
            col_name = f"{diag_col}_category"
            result_df[col_name] = result_df[diag_col].apply(getICD9Group)
            created_cols.append(col_name)
            # logger.info(f"Created {col_name} based on {diag_col}")
        else:
            logger.warning(f"Diagnosis column '{diag_col}' not found. Skipping categorization.")
            
    if created_cols:
        logger.info(f"Created category columns: {', '.join(created_cols)}")
    
    return result_df

def process_discharge_admission_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Process discharge and admission data by grouping similar categories.
    
    Args:
        df: DataFrame containing discharge and admission data
        
    Returns:
        DataFrame with processed discharge and admission data
    """
    logger.info("Processing discharge and admission data")
    
    # Create a copy to avoid modifying the original DataFrame
    result_df = df.copy()
    
    # Process discharge disposition
    discharge_col = 'discharge_disposition_id'
    if discharge_col in result_df.columns:
        logger.info(f"Processing {discharge_col}")
        # Convert to numeric, coercing errors to handle 'Unknown'
        result_df[discharge_col] = pd.to_numeric(result_df[discharge_col], errors='coerce')
        
        # Discharged Home: Map 6, 8 to 1
        result_df[discharge_col] = result_df[discharge_col].replace({6: 1, 8: 1})
        
        # Uncategorized/Unknown: Map 18, 25, 26, 12, NaN (from coerce) to 18
        result_df[discharge_col] = result_df[discharge_col].replace({25: 18, 26: 18, 12: 18})
        result_df[discharge_col] = result_df[discharge_col].fillna(18) # Map NaN to 18
        
        # Expired: Map 11, 19, 20, 21 to 11
        result_df[discharge_col] = result_df[discharge_col].replace({19: 11, 20: 11, 21: 11})
        
        # Hospice: Map 13, 14 to 13
        result_df[discharge_col] = result_df[discharge_col].replace({14: 13})
        
        # Discharged/Transferred to Hospital: Map 2, 9, 10, 23, 27, 28, 29 to 2
        result_df[discharge_col] = result_df[discharge_col].replace({9: 2, 10: 2, 23: 2, 27: 2, 28: 2, 29: 2})
        
        # Discharged/Transferred to Care Facility: Map 3, 4, 5, 15, 24 to 3
        result_df[discharge_col] = result_df[discharge_col].replace({4: 3, 5: 3, 15: 3, 24: 3})
        
        # Discharged to Outpatient Services: Map 16, 17 to 16
        result_df[discharge_col] = result_df[discharge_col].replace({17: 16})
        
        # Convert back to integer type
        result_df[discharge_col] = result_df[discharge_col].astype(int)
    else:
        logger.warning(f"Column '{discharge_col}' not found. Skipping processing.")

    # Process admission source
    admission_col = 'admission_source_id'
    if admission_col in result_df.columns:
        logger.info(f"Processing {admission_col}")
        # Convert to numeric, coercing errors
        result_df[admission_col] = pd.to_numeric(result_df[admission_col], errors='coerce')
        
        # Unknown/Invalid: Map 9, 15, 17, 20, 21, NaN to 9
        result_df[admission_col] = result_df[admission_col].replace({15: 9, 17: 9, 20: 9, 21: 9})
        result_df[admission_col] = result_df[admission_col].fillna(9) # Map NaN to 9
        
        # Physician/Clinic Referral: Map 1, 2, 3 to 1
        result_df[admission_col] = result_df[admission_col].replace({2: 1, 3: 1})
        
        # Transfer from Hospital: Map 4, 10, 22 to 4
        result_df[admission_col] = result_df[admission_col].replace({10: 4, 22: 4})
        
        # Transfer from Facility: Map 5, 6, 18, 19, 25, 26 to 5
        result_df[admission_col] = result_df[admission_col].replace({6: 5, 18: 5, 19: 5, 25: 5, 26: 5})
        
        # Delivery: Map 11, 12, 13, 14 to 11
        result_df[admission_col] = result_df[admission_col].replace({12: 11, 13: 11, 14: 11})
        
        # Convert back to integer type
        result_df[admission_col] = result_df[admission_col].astype(int)
    else:
         logger.warning(f"Column '{admission_col}' not found. Skipping processing.")
    
    return result_df

def process_age_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Process age data by converting age ranges to numeric midpoints.
    
    Args:
        df: DataFrame containing the age column
        
    Returns:
        DataFrame with processed age data
    """
    logger.info("Processing age data - converting ranges to midpoints")
    
    # Create a copy to avoid modifying the original DataFrame
    result_df = df.copy()
    
    # Define age range mapping to midpoints
    age_map = {
        '[0-10)': 5, 
        '[10-20)': 15, 
        '[20-30)': 25, 
        '[30-40)': 35, 
        '[40-50)': 45, 
        '[50-60)': 55, 
        '[60-70)': 65, 
        '[70-80)': 75, 
        '[80-90)': 85, 
        '[90-100)': 95
    }
    
    # Apply mapping
    age_col = 'age'
    if age_col in result_df.columns:
        # Handle 'Unknown' by mapping to NaN or a specific value like the mean/median if preferred
        result_df['age_numeric'] = result_df[age_col].map(age_map)
        
        # Handle 'Unknown' in original 'age' column if it exists after '?' replacement
        unknown_age_count = (result_df[age_col] == 'Unknown').sum()
        if unknown_age_count > 0:
            # Option 1: Fill with NaN
            # result_df['age_numeric'] = result_df['age_numeric'].fillna(np.nan)
            # Option 2: Fill with the mean/median of the mapped ages
            mean_age = result_df['age_numeric'].mean() # Use mean or median
            result_df['age_numeric'] = result_df['age_numeric'].fillna(mean_age)
            logger.info(f"Filled {unknown_age_count} 'Unknown' age values with mean age ({mean_age:.1f})")

        logger.info("Created 'age_numeric' column with midpoint age values")
    else:
         logger.warning(f"Column '{age_col}' not found. Skipping age processing.")
    
    return result_df

def generate_synthetic_data(
    real_data_file: str,
    synthetic_data_file: str,
    num_records: int = 250000
) -> None:
    """
    Generate synthetic data based on real_data_file and save to synthetic_data_file.
    Placeholder implementation: This example just duplicates real data as "synthetic."
    
    Args:
        real_data_file: Path to the real data CSV file.
        synthetic_data_file: Path to save the synthetic data CSV file.
        num_records: Number of synthetic records to generate.
    """
    logger.info(f"Generating synthetic data for {real_data_file} -> {synthetic_data_file}")
    try:
        import pandas as pd
        
        # Load the real data
        real_df = pd.read_csv(real_data_file)
        
        # Placeholder approach: randomly sample rows with replacement
        # so the row count is the number of records requested.
        synthetic_df = real_df.sample(n=num_records, replace=True, random_state=42)
        
        # Save synthetic data
        synthetic_df.to_csv(synthetic_data_file, index=False)
        logger.info(f"Synthetic data saved to {synthetic_data_file} with {len(synthetic_df)} rows")
    
    except Exception as e:
        logger.error(f"Error generating synthetic data: {e}")
        raise

def compare_datasets(datasets: dict) -> None:
    """
    Compare multiple datasets and generate a basic summary and plots.
    Placeholder implementation: logs basic stats and prints distribution plots for numeric columns.
    
    Args:
        datasets: A dictionary {dataset_name: file_path}.
    """
    logger.info("Comparing datasets and generating reports...")
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    
    # Ensure output directory for plots
    from pathlib import Path
    output_dir = Path("output/plots")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for name, file_path in datasets.items():
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Dataset '{name}' from '{file_path}': {len(df)} rows, {len(df.columns)} columns")
            
            # Log basic stats for numeric columns
            numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            if numeric_cols:
                desc = df[numeric_cols].describe().T
                logger.info(f"'{name}' numeric stats:\n{desc}")
                
                # Example: Plot hist for a single numeric column to demonstrate
                sample_col = numeric_cols[0]  # pick first numeric col
                sns.histplot(df[sample_col], kde=True)
                plt.title(f"Distribution of {sample_col} in {name}")
                plt.savefig(output_dir / f"{name}_{sample_col}_hist.png")
                plt.close()
                
        except Exception as e:
            logger.error(f"Error comparing dataset '{name}': {e}")
            continue

def perform_eda(df: pd.DataFrame, dataset_name: str = "eng_data") -> None:
    """
    Perform exploratory data analysis with visualizations, saving plots to dataset-specific directories.
    This is ported from the feature_pipeline for EDA.
    
    Args:
        df: DataFrame on which to perform EDA
        dataset_name: Name of the dataset for labeling outputs
    """
    logger.info("Starting exploratory data analysis...")

    # Create an output directory for EDA plots
    from pathlib import Path
    eda_dir = Path("output/plots") / f"eda_{dataset_name}"
    eda_dir.mkdir(parents=True, exist_ok=True)

    # Identify numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    logger.info(f"Performing EDA on numeric columns: {list(numeric_cols)}")

    # 1. Histograms & Box Plots
    for col in numeric_cols:
        plt.figure(figsize=(12, 5))
        # Histogram
        plt.subplot(1, 2, 1)
        sns.histplot(df[col].dropna(), kde=True)
        plt.title(f"Distribution of {col}")

        # Box Plot
        plt.subplot(1, 2, 2)
        if df[col].notna().any():
            sns.boxplot(x=df[col].dropna())
        plt.title(f"Box Plot of {col}")

        plt.tight_layout()
        plt.savefig(eda_dir / f"{col}_distribution.png")
        plt.close()

    # 2. Correlation Matrix
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr()
        plt.figure(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
        plt.title("Correlation Matrix")
        plt.tight_layout()
        plt.savefig(eda_dir / "correlation_matrix.png")
        plt.close()
    
    logger.info(f"EDA plots saved in {eda_dir}")

def run_pipeline(
    input_file: str = "output/data/diabetic_data.csv",
    output_file: str = "output/data/dia_eng_data.csv",
    drift_file: str = "output/data/dia_eng_data_drift.csv",
    synthetic_file: str = "output/data/syn_eng_data.csv",
    synthetic_drift_file: str = "output/data/syn_eng_data_drift.csv",
    num_synthetic_records: int = 250000,
    missing_threshold: float = 0.4,
    skip_engineer: bool = False,
    skip_drift: bool = False,
    skip_synthetic: bool = False,
    skip_comparison: bool = False,
    binary_classification: bool = False
) -> int:
    """
    Run the complete data engineering pipeline.
    
    Args:
        input_file: Path to the input CSV file
        output_file: Path to the engineered output CSV file
        drift_file: Path to the drift dataset CSV file
        synthetic_file: Path to the synthetic data CSV file
        synthetic_drift_file: Path to the synthetic drift dataset CSV file
        num_synthetic_records: Number of synthetic records to generate
        missing_threshold: Proportion of missing ('Unknown') values above which a column is dropped
        skip_engineer: Skip the main feature engineering steps
        skip_drift: Skip the drift dataset creation step
        skip_synthetic: Skip the synthetic data generation step
        skip_comparison: Skip the datasets comparison and visualization step
        binary_classification: Flag to handle binary classification
        
    Returns:
        0 if successful, 1 otherwise
    """
    try:
        logger.info("Starting data engineering pipeline")
        
        # Step 1: Load the raw data
        df = load_data(input_file)
        
        # OPTIONAL: Run EDA on the raw data if desired
        perform_eda(df.copy(), dataset_name="raw_data") # Use copy for EDA

        # Step 2: Remove duplicate patient encounters
        df = remove_duplicate_patients(df)
        
        # Step 3: Replace all question marks with 'Unknown'
        df = replace_question_marks(df)
        
        # Step 4: Drop columns with a high percentage of 'Unknown' values
        df = drop_high_missing_columns(df, threshold=missing_threshold)
        
        # Step 5: Binarize medication columns
        df = binarize_medications(df)
        
        # Step 6: Create engineered dataset (unless skipped)
        if not skip_engineer:
            logger.info("Running feature engineering steps")
            
            # Engineer base features (labs_per_day, total_visits, readmission flags)
            engineered_df = engineer_features(df, binary_classification)
            
            # Group ICD-9 codes into categories
            engineered_df = group_icd9_into_categories(engineered_df)
            
            # Process discharge and admission data
            engineered_df = process_discharge_admission_data(engineered_df)
            
            # Process age data (convert ranges to midpoints)
            engineered_df = process_age_data(engineered_df)
            
            # OPTIONAL: EDA on the final engineered data
            perform_eda(engineered_df.copy(), dataset_name="engineered_data") # Use copy for EDA

            # Save the engineered data
            save_data(engineered_df, output_file)
            logger.info(f"Engineered dataset saved to {output_file}")
        else:
            logger.info("Skipping feature engineering steps (grouping, age/discharge processing etc.)")
            # If skipping engineering, still save the cleaned data (duplicates removed, '?', high missing dropped, meds binarized)
            engineered_df = df # Use the cleaned df
            save_data(engineered_df, output_file)
            logger.info(f"Cleaned (but not fully engineered) dataset saved to {output_file}")

        # Step 7: Create drift dataset (unless skipped)
        if not skip_drift:
            logger.info("Creating drift dataset with significant feature modifications")
            
            # Load the data we just saved (either fully engineered or just cleaned)
            try:
                current_data_for_drift = load_data(output_file)
            except Exception as e:
                 logger.error(f"Could not load data from {output_file} to create drift dataset: {e}")
                 raise # Re-raise error as drift creation depends on this file
            
            # Create drift dataset with more substantial feature modifications
            drift_df = create_drift_dataset(current_data_for_drift)
            
            # Save the drift data
            save_data(drift_df, drift_file)
            logger.info(f"Drift dataset saved to {drift_file}")
        else:
            logger.info("Skipping drift dataset creation step")
        
        # Step 8: Synthetic Data Generation
        if not skip_synthetic:
            # Generate synthetic data based on the primary engineered output file
            if os.path.exists(output_file):
                 generate_synthetic_data(
                     real_data_file=output_file,
                     synthetic_data_file=synthetic_file,
                     num_records=num_synthetic_records
                 )
            else:
                 logger.warning(f"File {output_file} not found, skipping synthetic data generation for it.")

            # Generate synthetic data based on the drift output file
            if os.path.exists(drift_file):
                 generate_synthetic_data(
                     real_data_file=drift_file,
                     synthetic_data_file=synthetic_drift_file,
                     num_records=num_synthetic_records
                 )
            else:
                 logger.warning(f"File {drift_file} not found, skipping synthetic data generation for it.")
        else:
            logger.info("Skipping synthetic data generation")

        # Step 9: Comparison and Visualization
        if not skip_comparison:
             # Check which files actually exist before trying to compare them
             datasets_to_compare = {}
             potential_datasets = {
                 'Engineered Data': output_file,
                 'Drift Data': drift_file,
                 'Synthetic Data': synthetic_file,
                 'Synthetic Drift Data': synthetic_drift_file
             }
             for name, path in potential_datasets.items():
                 if os.path.exists(path):
                     datasets_to_compare[name] = path
                 else:
                     logger.warning(f"File for '{name}' ({path}) not found. Skipping from comparison.")
                     
             if datasets_to_compare:
                 compare_datasets(datasets_to_compare)
             else:
                 logger.warning("No datasets available for comparison.")
        else:
            logger.info("Skipping dataset comparison and visualization")
        
        logger.info("Data engineering pipeline completed successfully")
        return 0
        
    except Exception as e:
        logger.error(f"Data engineering pipeline failed: {e}")
        logger.error(traceback.format_exc()) # Log full traceback
        return 1

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Data Engineering Pipeline for Diabetic Readmission Prediction")
    parser.add_argument("--input-file", type=str, default="output/data/diabetic_data.csv",
                        help="Path to the input CSV file (default: output/data/diabetic_data.csv)")
    parser.add_argument("--output-file", type=str, default="output/data/dia_eng_data.csv",
                        help="Path to the engineered output CSV file (default: output/data/dia_eng_data.csv)")
    parser.add_argument("--drift-file", type=str, default="output/data/dia_eng_data_drift.csv",
                        help="Path to the drift dataset CSV file (default: output/data/dia_eng_data_drift.csv)")
    parser.add_argument("--synthetic-file", type=str, default="output/data/syn_eng_data.csv",
                        help="Path to the synthetic data CSV file (default: output/data/syn_eng_data.csv)")
    parser.add_argument("--synthetic-drift-file", type=str, default="output/data/syn_eng_data_drift.csv",
                        help="Path to the synthetic drift dataset CSV file (default: output/data/syn_eng_data_drift.csv)")
    parser.add_argument("--missing-threshold", type=float, default=0.4,
                        help="Proportion of missing values to drop a column (default: 0.4)")
    parser.add_argument("--skip-engineer", action="store_true",
                        help="Skip the main feature engineering steps (grouping, age/discharge processing etc.)")
    parser.add_argument("--skip-drift", action="store_true",
                        help="Skip the drift dataset creation step")
    parser.add_argument("--skip-synthetic", action="store_true",
                        help="Skip synthetic data generation step")
    parser.add_argument("--skip-comparison", action="store_true",
                        help="Skip datasets comparison and visualization step")
    parser.add_argument("--num-synthetic-records", type=int, default=250000,
                        help="Number of synthetic records to generate (default: 250000)")
    parser.add_argument("--binary-classification", "-bc", action="store_true",
                        help="Use binary classification (treat >30 days as not readmitted)")
    
    args = parser.parse_args()
    
    # Run the pipeline
    exit_code = run_pipeline(
        input_file=args.input_file,
        output_file=args.output_file,
        drift_file=args.drift_file,
        synthetic_file=args.synthetic_file,
        synthetic_drift_file=args.synthetic_drift_file,
        num_synthetic_records=args.num_synthetic_records,
        missing_threshold=args.missing_threshold,
        skip_engineer=args.skip_engineer,
        skip_drift=args.skip_drift,
        skip_synthetic=args.skip_synthetic,
        skip_comparison=args.skip_comparison,
        binary_classification=args.binary_classification
    )
    
    # Exit with the appropriate code
    exit(exit_code)
