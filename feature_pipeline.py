#!/usr/bin/env python3
"""
Feature Pipeline for Diabetic Readmission Prediction

This module handles feature selection, encoding, and scaling for the diabetic readmission prediction system.
It processes the engineered datasets from data_eng_pipeline.py and prepares them for model training.
"""

import os
import sys
import json
import logging
from constants import LOGS_DIR
import argparse
import traceback
import multiprocessing
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Union, NamedTuple, Set, Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from sklearn.base import BaseEstimator, TransformerMixin
import matplotlib.pyplot as plt
import seaborn as sns
import aiofiles
import joblib

# Import constants
from constants import TARGET_COLUMNS, FEATURES_DIR, LOGS_DIR, DATA_DIR

# Data handling
import pandas as pd
from joblib import Parallel, delayed

# ML libraries
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import (
    SelectKBest, mutual_info_classif, f_classif, 
    VarianceThreshold, RFECV, SelectFromModel
)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, recall_score, accuracy_score

# Visualization
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Additional ML libraries
import xgboost as xgb

# Async operations
import asyncio
import aiofiles

# Create log directory
log_dir = LOGS_DIR
log_dir.mkdir(parents=True, exist_ok=True)

# Remove global logger - this is one source of duplicate logs
# logger = logging.getLogger(__name__)

class DataSplit(NamedTuple):
    """Type for holding train/validation/test split data."""
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

class FeaturePipeline:
    """Comprehensive feature processing pipeline including EDA, encoding, and selection.
    
    This pipeline handles the entire feature engineering process:
    1. Data loading and cleaning
    2. Exploratory data analysis with visualizations
    3. Feature encoding (categorical to numerical)
    4. Feature selection (removing irrelevant features)
    5. Feature scaling
    6. Train/validation/test splitting
    """
    
    def __init__(self, 
                 output_dir: str = 'output', 
                 n_jobs: Optional[int] = max(1, multiprocessing.cpu_count() - 4),
                 train_size: float = 0.7,
                 validation_size: float = 0.1,
                 test_size: float = 0.2,
                 random_state: int = 77,
                 n_features: int = 7,
                 binary_classification: bool = False):
        """Initialize the feature pipeline with configuration parameters.
        
        Args:
            output_dir: Directory to save processed files and visualizations
            n_jobs: Number of parallel jobs to run (-1 for all cores)
            train_size: Proportion of data to use for training
            validation_size: Proportion of data to use for validation
            test_size: Proportion of data to use for testing
            random_state: Random seed for reproducibility
            n_features: Number of features to select (default: 7)
            binary_classification: Flag to handle binary classification
        """
        # Store configuration
        self.output_dir = Path(output_dir)
        self.n_jobs = n_jobs
        self.train_size = train_size
        self.validation_size = validation_size
        self.test_size = test_size
        self.random_state = random_state
        self.n_features = n_features
        self.binary_classification = binary_classification
        
        # Create output directories
        self.data_dir = self.output_dir / 'data'
        self.plots_dir = self.output_dir / 'plots'
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize preprocessing objects
        self.scaler = StandardScaler()
        self.encoders: Dict[str, LabelEncoder] = {}
        
        # Set up logger
        self.logger = self._setup_logger()
        
        # Store feature performance metrics
        self.feature_performance: Dict[str, Dict[str, Any]] = {}
        
        self.logger.info(f"Initialized FeaturePipeline with output_dir={output_dir}, n_jobs={n_jobs}")
        self.logger.info(f"Split sizes: train={train_size}, validation={validation_size}, test={test_size}")
        self.logger.info(f"Number of features to select: {n_features}")
        
    def _setup_logger(self) -> logging.Logger:
        """Set up logging configuration.
        
        Returns:
            Configured logger instance
        """
        # Use a unique name for this instance to avoid conflicts with root logger
        logger = logging.getLogger(f"{__name__}.FeaturePipeline")
        logger.setLevel(logging.INFO)
        
        # Always clear existing handlers to avoid duplicates
        if logger.handlers:
            for handler in logger.handlers:
                logger.removeHandler(handler)
        
        # Create console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Create file handler
        log_dir = LOGS_DIR
        log_dir.mkdir(exist_ok=True, parents=True)
        
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_handler = logging.FileHandler(
            log_dir / f'feature_pipeline_{current_time}.log'
        )
        file_handler.setLevel(logging.INFO)
        
        # Create formatter and add to handlers
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)
        
        # Add handlers to logger
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
        
        # Prevent propagation to root logger to avoid duplicate logs
        logger.propagate = False
        
        return logger
        
    def load_data(self, input_path: str | Path) -> pd.DataFrame:
        """Load data from CSV file with flexible path resolution.
        
        This method tries multiple possible locations for the input file,
        making it more robust to different directory structures.
        
        Args:
            input_path: Path to the input CSV file (can be relative or absolute)
            
        Returns:
            Loaded DataFrame
            
        Raises:
            FileNotFoundError: If the file cannot be found in any of the checked locations
        """
        # Remove duplicate log message at the beginning
        # self.logger.info(f"Loading data from {input_path}")
        
        # Convert input_path to Path object
        input_path = Path(input_path)
        
        # List of possible locations to check
        possible_paths = [
            input_path,
            self.data_dir / input_path.name,
            Path('data') / input_path.name,
            Path('input') / input_path.name
        ]
        
        for path in possible_paths:
            if path.exists():
                self.logger.info(f"Loading data from {path}")
                df = pd.read_csv(path)
                self.logger.info(f"Loaded {len(df)} rows")
                return df
        
        raise FileNotFoundError(
            f"Could not find data file in any of these locations: {[str(p) for p in possible_paths]}"
        )
        
    def perform_eda(self, df: pd.DataFrame, dataset_name: str):
        """Perform exploratory data analysis with visualizations, saving plots to dataset-specific directories."""
        dataset_plot_dir = self.plots_dir / dataset_name
        dataset_plot_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info("Starting exploratory data analysis...")
        
        # Ensure readmitted is numeric for plotting
        df = df.copy()
        if not pd.api.types.is_numeric_dtype(df['readmitted']):
            # Keep original values for three-category analysis
            df['readmitted_orig'] = df['readmitted']
            # Binary classification mapping: convert to binary target (readmitted within 30 days or not)
            readmit_map = {'NO': 0, '<30': 1, '>30': 0}
            df['readmitted'] = pd.to_numeric(df['readmitted'].map(readmit_map))
            # Create readable labels for plots
            df['readmitted_label'] = df['readmitted'].map({0: 'Not readmitted <30 days', 1: 'Readmitted <30 days'})
            # Create three-category labels for detailed analysis
            readmit_map_full = {'NO': 'No readmission', '<30': 'Readmitted <30 days', '>30': 'Readmitted >30 days'}
            df['readmitted_full'] = df['readmitted_orig'].map(readmit_map_full)
        
        # 1. Numeric Features Analysis - Create histograms and box plots for each numeric feature
        # Get numeric columns that are meaningful for analysis
        numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns]
        self.logger.info(f"Analyzing numeric features: {numeric_cols}")
        self.logger.info("Generating EDA plots...")
        
        for col in numeric_cols:
            self.logger.debug(f"Analyzing feature: {col}")
            # Binary classification plots
            plt.figure(figsize=(12, 5))
            
            # Distribution by readmission - histogram showing distribution of feature by readmission status
            plt.subplot(1, 2, 1)
            has_data = False
            for readmit in [0, 1]:
                data = df[df['readmitted'] == readmit][col].dropna()
                if len(data) > 0:
                    n_bins = min(30, len(np.unique(data)))
                    plt.hist(data, 
                            bins=n_bins,
                            alpha=0.5, 
                            label='Readmitted <30 days' if readmit == 1 else 'Not readmitted <30 days',
                            density=False)
                    has_data = True
            
            plt.title(f'Distribution of {col} by Readmission (<30 days)')
            plt.xlabel(col)
            plt.ylabel('Count')
            if has_data:
                plt.legend()
            
            # Box plot - shows median, quartiles, and outliers for each readmission group
            plt.subplot(1, 2, 2)
            if df[col].notna().any():
                sns.boxplot(data=df, x='readmitted_label', y=col)
            else:
                plt.text(0.5, 0.5, 'No data available', 
                        horizontalalignment='center',
                        verticalalignment='center')
            plt.title(f'Box Plot of {col} by Readmission')
            plt.xlabel('Readmission Status')
            plt.ylabel(col)
            plt.xticks(rotation=45)
            
            plt.tight_layout()
            plt.savefig(dataset_plot_dir / f'{col}_analysis.png')
            plt.close()
            
            # Three-category plots - more detailed analysis with all three readmission categories
            plt.figure(figsize=(12, 5))
            
            # Distribution by readmission (three categories)
            plt.subplot(1, 2, 1)
            has_data = False
            for category in ['NO', '<30', '>30']:
                data = df[df['readmitted_orig'] == category][col].dropna()
                if len(data) > 0:
                    n_bins = min(30, len(np.unique(data)))
                    plt.hist(data, 
                            bins=n_bins,
                            alpha=0.5, 
                            label=readmit_map_full[category],
                            density=False)
                    has_data = True
            
            plt.title(f'Distribution of {col} by Readmission (All Categories)')
            plt.xlabel(col)
            plt.ylabel('Count')
            if has_data:
                plt.legend()
            
            # Box plot (three categories) - more detailed view with all readmission categories
            plt.subplot(1, 2, 2)
            if df[col].notna().any():
                sns.boxplot(data=df, x='readmitted_full', y=col)
            else:
                plt.text(0.5, 0.5, 'No data available', 
                        horizontalalignment='center',
                        verticalalignment='center')
            plt.title(f'Box Plot of {col} by Readmission (All Categories)')
            plt.xlabel('Readmission Status')
            plt.ylabel(col)
            plt.xticks(rotation=45)
            
            plt.tight_layout()
            plt.savefig(dataset_plot_dir / f'{col}_analysis_full.png')
            plt.close()
            self.logger.debug(f"Completed analysis of {col}")
        
        # 2. Correlation Matrix - Visualize relationships between numeric features
        if len(numeric_cols) > 1:
            plt.figure(figsize=(12, 10))
            
            # Filter important correlations and create heatmap
            corr = df[numeric_cols].corr()
            mask = np.triu(np.ones_like(corr, dtype=bool))  # Create mask for upper triangle
            sns.heatmap(
                corr,
                mask=mask,
                annot=True,
                fmt='.2f',
                cmap='coolwarm',
                center=0,
                square=True,
                linewidths=0.5,
                annot_kws={'size': 8}
            )
            plt.title('Correlation Matrix')
            plt.tight_layout()
            plt.savefig(dataset_plot_dir / 'correlation_matrix.png')
            plt.close()
        
        # 3. Categorical Features Analysis
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        chi_square_results = {}
        
        for col in categorical_cols:
            if col not in ['readmitted', 'readmitted_label', 'readmitted_orig', 'readmitted_full']:
                # Binary classification plot
                contingency = pd.crosstab(df[col], df['readmitted'])
                chi2, p_value = stats.chi2_contingency(contingency)[:2]
                chi_square_results[col] = {'chi2': chi2, 'p_value': p_value}
                
                # Create stacked percentage plot
                plt.figure(figsize=(12, 6))
                props = contingency.div(contingency.sum(axis=1), axis=0) * 100
                
                # Plot bars
                bottom = np.zeros(len(props.index))
                readmit_labels = {0: 'Not readmitted <30 days', 1: 'Readmitted <30 days'}
                for readmit in sorted(props.columns):
                    plt.bar(range(len(props.index)), props[readmit], 
                           bottom=bottom, label=readmit_labels[readmit])
                    bottom += props[readmit]
                
                plt.title(f'{col} vs Readmission (Chi-square p={p_value:.3f})')
                plt.xlabel(col)
                plt.ylabel('Percentage')
                plt.xticks(range(len(props.index)), props.index, 
                          rotation=45, ha='right')
                plt.legend(title='Readmission Status')
                plt.tight_layout()
                plt.savefig(dataset_plot_dir / f'{col}_analysis.png')
                plt.close()
                
                # Three-category plot
                contingency_full = pd.crosstab(df[col], df['readmitted_orig'])
                chi2_full, p_value_full = stats.chi2_contingency(contingency_full)[:2]
                
                plt.figure(figsize=(12, 6))
                props_full = contingency_full.div(contingency_full.sum(axis=1), axis=0) * 100
                
                bottom = np.zeros(len(props_full.index))
                for category in ['NO', '<30', '>30']:
                    plt.bar(range(len(props_full.index)), props_full[category], 
                           bottom=bottom, label=readmit_map_full[category])
                    bottom += props_full[category]
                
                plt.title(f'{col} vs Readmission - All Categories (Chi-square p={p_value_full:.3f})')
                plt.xlabel(col)
                plt.ylabel('Percentage')
                plt.xticks(range(len(props_full.index)), props_full.index, 
                          rotation=45, ha='right')
                plt.legend(title='Readmission Status')
                plt.tight_layout()
                plt.savefig(dataset_plot_dir / f'{col}_analysis_full.png')
                plt.close()
        
        # 4. Missing Values Analysis
        missing = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
        missing = missing[missing > 0]
        
        if not missing.empty:
            plt.figure(figsize=(12, 6))
            sns.barplot(x=missing.index, y=missing.values)
            plt.title('Missing Values (%)')
            plt.xticks(rotation=45, ha='right')
            plt.ylabel('Percentage Missing')
            plt.tight_layout()
            plt.savefig(dataset_plot_dir / 'missing_values.png')
            plt.close()
        
        # 5. Target Distribution (both versions)
        # Binary classification
        plt.figure(figsize=(10, 6))
        sns.countplot(data=df, x='readmitted_label')
        plt.title('Distribution of Readmission (<30 days)')
        plt.xlabel('Readmission Status')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(dataset_plot_dir / 'target_distribution.png')
        plt.close()
        
        # Three categories
        plt.figure(figsize=(10, 6))
        sns.countplot(data=df, x='readmitted_full')
        plt.title('Distribution of Readmission (All Categories)')
        plt.xlabel('Readmission Status')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(dataset_plot_dir / 'target_distribution_full.png')
        plt.close()
        
        # 6. Save Summary Statistics
        stats_file = dataset_plot_dir / 'basic_stats.txt'
        with open(stats_file, 'w') as f:
            f.write("Basic Statistics:\n")
            f.write(df.describe().to_string())
            
        self.logger.info("EDA completed successfully")
        
    def is_numeric_column(self, series: pd.Series) -> bool:
        """Check if a column should be treated as numeric."""
        try:
            # Check if column is already numeric
            if pd.api.types.is_numeric_dtype(series):
                # Exclude IDs and binary columns
                unique_count = len(series.unique())
                if 'id' in series.name.lower() or unique_count <= 2:
                    return False
                return True
            return False
        except:
            return False
        
    def encode_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical features using multiple encoding methods."""
        self.logger.info("Encoding features...")
        encoded_df = df.copy()
        
        # One-hot encode readmitted column first
        if 'readmitted' in df.columns:
            if self.binary_classification:
                # Create binary classification columns
                encoded_df['less_than_30day'] = (df['readmitted'] == '<30').astype(int)
                encoded_df['not_readmitted'] = ((df['readmitted'] == 'NO') | (df['readmitted'] == '>30')).astype(int)
            else:
                # Create one-hot encoded columns for three-class classification
                encoded_df['less_than_30day'] = (df['readmitted'] == '<30').astype(int)
                encoded_df['more_than_30day'] = (df['readmitted'] == '>30').astype(int)
                encoded_df['not_readmitted'] = (df['readmitted'] == 'NO').astype(int)
            
            # Drop original readmitted column
            encoded_df = encoded_df.drop('readmitted', axis=1)
        
        # Identify column types - be more careful about identifying categorical columns
        numeric_cols = []
        categorical_cols = []
        
        for col in df.columns:
            if col == 'readmitted' or col in ['less_than_30day', 'more_than_30day', 'not_readmitted']:
                # Skip target columns
                continue
                
            # Check if the column contains any string values
            if df[col].dtype == 'object' or df[col].dtype.name == 'category':
                categorical_cols.append(col)
            # Check explicitly if all values can be converted to float
            elif df[col].dtype.kind in 'iuf':  # integer, unsigned integer, or float
                numeric_cols.append(col)
            else:
                # For all other types, check if they contain any non-numeric values
                try:
                    # Try to convert to float to check if it's numeric
                    df[col].astype(float)
                    numeric_cols.append(col)
                except (ValueError, TypeError):
                    # If conversion fails, it has non-numeric values
                    categorical_cols.append(col)
                    self.logger.warning(f"Column {col} has non-numeric values and will be treated as categorical")
        
        self.logger.info(f"Identified {len(numeric_cols)} numeric columns and {len(categorical_cols)} categorical columns")
        
        # Scale numeric features
        if len(numeric_cols) > 0:
            # Use a new scaler instance for each dataset to avoid cross-dataset issues
            if not hasattr(self, 'scaler') or self.scaler is None:
                self.scaler = StandardScaler()
                
            try:
                # Only fit and transform if there are numeric columns
                encoded_df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])
            except Exception as e:
                self.logger.error(f"Error during scaling numeric features: {str(e)}")
                self.logger.warning("Skipping scaling for this dataset due to errors. Using original values.")
                # Keep original values for numeric columns if scaling fails
        
        # Encode categorical features
        for col in categorical_cols:
            try:
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                    # Fit on unique values including a special token for unseen
                    unique_vals = np.append(df[col].astype(str).unique(), ['UNK'])
                    self.encoders[col].fit(unique_vals)
                    encoded_df[col] = self.encoders[col].transform(df[col].astype(str))
                else:
                    # Transform with handling for unseen values
                    encoded_df[col] = self._transform_with_unknown(
                        self.encoders[col], 
                        df[col].astype(str)
                    )
            except Exception as e:
                self.logger.error(f"Error encoding {col}: {str(e)}")
                self.logger.warning(f"Using original values for column {col} due to encoding error")
                # Keep original values if encoding fails
                
        return encoded_df
        
    def _transform_with_unknown(self, encoder: LabelEncoder, series: pd.Series) -> np.ndarray:
        """Transform with handling for unknown values.
        
        This transforms a series using a fitted LabelEncoder, but handles values
        not seen during training by assigning them a special 'unknown' category.
        
        Args:
            encoder: Fitted LabelEncoder
            series: Series to transform
            
        Returns:
            Encoded numpy array
        """
        try:
            return encoder.transform(series.astype(str))
        except ValueError as e:
            self.logger.warning(f"Unknown categories found in transform: {e}")
            # Get the unique values in the current series
            current_values = set(series.astype(str).unique())
            # Get the values the encoder knows about
            known_values = set(encoder.classes_)
            # Find values in current data not seen during training
            unknown_values = current_values - known_values
            self.logger.warning(f"Unknown values: {unknown_values}")
            
            # Use pandas' categorical to handle unknown values
            # by mapping them to -1
            result = np.array([-1] * len(series))
            known_mask = series.astype(str).isin(known_values)
            result[known_mask] = encoder.transform(series[known_mask].astype(str))
            return result
        
    def select_features(self, df: pd.DataFrame, dataset_name: str = "dataset") -> Tuple[pd.DataFrame, List[str]]:
        """
        Select the most important features using multiple methods.
        
        Args:
            df: Input dataframe with features and target
            dataset_name: Name of the dataset for logging
            
        Returns:
            Tuple of (dataframe with selected features, list of selected feature names)
        """
        self.logger.info(f"Selecting top {self.n_features} features...")
        
        try:
            # Determine target column(s) based on binary_classification setting
            target_cols = []
            if self.binary_classification:
                # In binary mode, only look for binary classification target columns
                for col in ['less_than_30day', 'not_readmitted', 'readmitted']:
                    if col in df.columns:
                        target_cols.append(col)
            else:
                # In multi-class mode, look for all target columns
                for col in ['less_than_30day', 'more_than_30day', 'not_readmitted', 'readmitted']:
                    if col in df.columns:
                        target_cols.append(col)
            
            if not target_cols:
                self.logger.error("No target columns found in the dataset")
                raise ValueError("No target column found in the dataset")
            
            # Get feature columns (exclude target columns and 'age' column)
            exclude_cols = target_cols + ['encounter_id', 'patient_nbr', 'age']
            feature_cols = [col for col in df.columns if col not in exclude_cols]
            
            # Prefer age_numeric over age if available
            if 'age' in df.columns and 'age_numeric' in df.columns:
                self.logger.info("Excluding 'age' column from feature selection, using 'age_numeric' instead")
            elif 'age' in df.columns and 'age_numeric' not in df.columns:
                self.logger.warning("'age_numeric' not found but 'age' is being excluded. Consider converting age ranges to numeric values.")
            
            X = df[feature_cols]
            y = df[target_cols[0]]  # Use first target column for feature selection
            
            self.logger.info(f"Found {len(feature_cols)} features and {len(target_cols)} target columns")
            self.logger.info(f"Using target columns: {target_cols}")
            
            # Remove constant features
            selector = VarianceThreshold()
            X_var = selector.fit_transform(X)
            non_constant_features = X.columns[selector.get_support()].tolist()
            X = X[non_constant_features]
            
            self.logger.info(f"Removed constant features. {len(non_constant_features)} features remaining")
            
            # Multiple feature selection methods
            methods = {
                'mutual_info': mutual_info_classif,
                'f_classif': f_classif
            }
            
            feature_scores = {}
            for method_name, method_func in methods.items():
                try:
                    selector = SelectKBest(score_func=method_func, k='all')
                    selector.fit(X, y)
                    feature_scores[method_name] = dict(zip(X.columns, selector.scores_))
                    self.logger.info(f"Completed {method_name} feature selection")
                except Exception as e:
                    self.logger.warning(f"Error using {method_name} for feature selection: {str(e)}")
                    continue
            
            if not feature_scores:
                self.logger.warning("All feature selection methods failed. Using all features.")
                selected_features = feature_cols[:min(self.n_features, len(feature_cols))]
                self.feature_importance = pd.DataFrame({
                    'feature': feature_cols,
                    'importance': [1.0] * len(feature_cols)
                })
                return df[selected_features + target_cols], selected_features
            
            # Combine scores from different methods
            combined_scores = pd.DataFrame(feature_scores).mean(axis=1)
            
            # Create feature importance DataFrame
            self.feature_importance = pd.DataFrame({
                'feature': combined_scores.index,
                'importance': combined_scores.values
            }).sort_values('importance', ascending=False)
            
            # Select top N features
            selected_features = self.feature_importance['feature'].head(self.n_features).tolist()
            
            # Ensure number_inpatient is included if available
            if 'number_inpatient' in feature_cols and 'number_inpatient' not in selected_features:
                selected_features.append('number_inpatient')
                self.logger.info("Added 'number_inpatient' to selected features")
            
            # Create output directory if it doesn't exist
            output_dir = self.output_dir / 'features'
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Plot feature importance
            plt.figure(figsize=(12, 8))
            plt.barh(self.feature_importance['feature'].head(self.n_features), 
                    self.feature_importance['importance'].head(self.n_features))
            plt.title(f'Top {self.n_features} Features by Importance')
            plt.xlabel('Importance Score')
            plt.tight_layout()
            plt.savefig(output_dir / f'{dataset_name}_feature_importance.png')
            plt.close()
            
            # Save feature importance to CSV
            self.feature_importance.to_csv(output_dir / f'{dataset_name}_feature_importance.csv', index=False)
            
            self.logger.info(f"Selected {len(selected_features)} features: {', '.join(selected_features)}")
            return df[selected_features + target_cols], selected_features
            
        except Exception as e:
            self.logger.error(f"Error in feature selection: {str(e)}")
            self.logger.error(traceback.format_exc())
            
            # Fallback: return all features up to n_features
            feature_cols = [col for col in df.columns if col not in target_cols and col != 'age']
            selected_features = feature_cols[:min(self.n_features, len(feature_cols))]
            self.feature_importance = pd.DataFrame({
                'feature': feature_cols,
                'importance': [1.0] * len(feature_cols)
            })
            self.logger.warning(f"Using fallback feature selection: {len(selected_features)} features")
            return df[selected_features + target_cols], selected_features
    
    def select_optimal_features(self, df: pd.DataFrame, 
                              target_columns: List[str],
                              model_types: Optional[List[str]] = None,
                              recall_weight: float = 0.6,
                              max_features: int = 20,
                              cv_folds: int = 5,
                              correlation_threshold: float = 0.8) -> Dict[str, List[str]]:
        """Select optimal features for different model types with hyperparameter optimization.
        
        Args:
            df: Dataframe with features and target columns
            target_columns: List of target columns for prediction
            model_types: List of model types to optimize features for
            recall_weight: Weight to give recall vs. precision (higher = favor recall)
            max_features: Maximum number of features to select
            cv_folds: Number of cross-validation folds
            correlation_threshold: Threshold for correlation-based feature removal
            
        Returns:
            Dictionary mapping model types to their optimal feature sets
        """
        if model_types is None:
            model_types = ['logistic', 'rf', 'xgboost']
            
        self.logger.info(f"Selecting optimal features for models: {model_types}")
        
        # Step 1: Engineer features and reduce multicollinearity
        self.logger.info("Preparing data for feature selection")
        try:
            # Default to all model types if not specified
            if model_types is None:
                from training_pipeline import ModelTrainer
                trainer = ModelTrainer()
                model_types = list(trainer._initialize_models().keys())
            
            # Filter target columns based on binary_classification setting
            if self.binary_classification:
                # Keep only binary classification columns
                valid_target_columns = [col for col in target_columns if col in ['less_than_30day', 'not_readmitted']]
            else:
                valid_target_columns = target_columns
                
            self.logger.info(f"Using target columns for feature selection: {valid_target_columns}")
            
            # Prepare data - find the first available target column
            target_col = None
            for col in valid_target_columns:
                if col in df.columns:
                    target_col = col
                    break
            
            if target_col is None:
                self.logger.error("No target columns found for feature selection")
                return {}
            
            X = df.drop(columns=[col for col in valid_target_columns if col in df.columns])
            y = df[target_col]
            
            # Keep track of original columns for models that can't do feature selection
            all_features = X.columns.tolist()
            
            # Create a balanced scoring function that emphasizes recall
            balanced_scorer = make_scorer(
                lambda y_true, y_pred: (recall_weight * recall_score(y_true, y_pred, average='weighted', zero_division=0)) + 
                                       ((1 - recall_weight) * accuracy_score(y_true, y_pred))
            )
            
            # Get initial feature importance using multiple methods
            feature_importance = {}
            
            # 1. Statistical feature selection (works with any model)
            self.logger.info("Calculating statistical feature importance")
            for method_name, method_func in {
                'mutual_info': mutual_info_classif,
                'f_classif': f_classif
            }.items():
                try:
                    selector = SelectKBest(score_func=method_func, k='all')
                    selector.fit(X, y)
                    feature_importance[method_name] = dict(zip(X.columns, selector.scores_))
                except Exception as e:
                    self.logger.warning(f"Error in {method_name}: {str(e)}")
            
            # 2. Model-based feature importance (for models that support it)
            self.logger.info("Calculating model-based feature importance")
            from sklearn.ensemble import RandomForestClassifier
            import xgboost as xgb
            
            # Only tree-based models here as they're most reliable for feature importance
            model_importances = {
                'random_forest': RandomForestClassifier(n_estimators=100, random_state=self.random_state),
                'xgboost': xgb.XGBClassifier(random_state=self.random_state)
            }
            
            for model_name, model in model_importances.items():
                try:
                    model.fit(X, y)
                    feature_importance[model_name] = dict(zip(X.columns, model.feature_importances_))
                except Exception as e:
                    self.logger.warning(f"Error in {model_name} importance: {str(e)}")
            
            # Calculate average importance score across methods
            if not feature_importance:
                self.logger.error("All feature ranking methods failed")
                return {model: all_features[:min(10, len(all_features))] for model in model_types}
            
            combined_ranks = pd.DataFrame(feature_importance).fillna(0)
            
            # Normalize scores
            for col in combined_ranks.columns:
                if combined_ranks[col].sum() > 0:
                    combined_ranks[col] = combined_ranks[col] / combined_ranks[col].sum()
            
            # Average score across methods
            combined_ranks['avg_score'] = combined_ranks.mean(axis=1)
            
            # Save feature importance visualization
            self.logger.info("Creating feature importance visualizations")
            plot_dir = Path(self.output_dir) / 'plots'  # Use 'plots' instead of 'eda'
            plot_dir.mkdir(parents=True, exist_ok=True)
            
            try:
                plt.figure(figsize=(12, 8))
                top_features = combined_ranks.nlargest(min(20, len(combined_ranks)), 'avg_score')
                sns.barplot(x='avg_score', y=top_features.index, data=top_features)
                plt.title('Top Features by Average Importance Score')
                plt.subplots_adjust(left=0.3)  # Add space for feature names
                plt.savefig(plot_dir / 'feature_importance.png')
                plt.close()
            except Exception as e:
                self.logger.warning(f"Error plotting feature importance: {str(e)}")
            
            # Save feature importance to CSV
            try:
                combined_ranks.sort_values('avg_score', ascending=False).to_csv(
                    self.output_dir / 'features' / 'feature_importance.csv'
                )
            except Exception as e:
                self.logger.warning(f"Error saving feature importance to CSV: {str(e)}")
            
            # Model-specific feature selection
            self.logger.info("Selecting model-specific features")
            model_features = {}
            
            # For each model type, select appropriate features
            for model_name in model_types:
                self.logger.info(f"Selecting optimal features for {model_name}...")
                
                try:
                    # Different selection strategies based on model type
                    if model_name == 'logistic':
                        # Logistic regression works best with uncorrelated features
                        from sklearn.linear_model import LogisticRegression
                        
                        # Scale data for logistic regression
                        scaler = StandardScaler()
                        X_scaled = scaler.fit_transform(X)
                        
                        # L1-based feature selection
                        selector = SelectFromModel(
                            LogisticRegression(penalty='l1', solver='liblinear', C=0.1, 
                                              random_state=self.random_state, max_iter=3000, tol=1e-4),
                            max_features=max_features
                        )
                        
                        try:
                            selector.fit(X_scaled, y)
                            selected_features = X.columns[selector.get_support()].tolist()
                        except Exception as e:
                            self.logger.warning(f"L1 selection failed for logistic: {str(e)}")
                            # Fallback to top features
                            selected_features = combined_ranks.nlargest(max_features, 'avg_score').index.tolist()
                        
                    elif model_name == 'knn':
                        # KNN works best with normalized, uncorrelated features
                        # Since KNN has no built-in feature importance, use statistical methods
                        self.logger.info("Using mutual information for KNN feature selection")
                        
                        # First, select top features by mutual information
                        try:
                            mi_selector = SelectKBest(mutual_info_classif, k=min(max_features*2, X.shape[1]))
                            mi_selector.fit(X, y)
                            initial_features = X.columns[mi_selector.get_support()].tolist()
                            
                            # Remove highly correlated features
                            selected_features = []
                            corr_matrix = X[initial_features].corr().abs()
                            
                            # Greedy selection of uncorrelated features
                            remaining_features = initial_features.copy()
                            while len(selected_features) < max_features and remaining_features:
                                # Get feature with highest remaining MI score
                                best_feature = remaining_features[0]
                                if len(remaining_features) > 1:
                                    best_feature = max(
                                        remaining_features,
                                        key=lambda f: mi_selector.scores_[X.columns.get_loc(f)]
                                    )
                                
                                selected_features.append(best_feature)
                                remaining_features.remove(best_feature)
                                
                                # Remove correlated features
                                to_remove = []
                                for f in remaining_features:
                                    if best_feature in corr_matrix.columns and f in corr_matrix.index:
                                        if corr_matrix.loc[f, best_feature] > correlation_threshold:
                                            to_remove.append(f)
                                
                                for f in to_remove:
                                    if f in remaining_features:
                                        remaining_features.remove(f)
                        except Exception as e:
                            self.logger.warning(f"KNN feature selection failed: {str(e)}")
                            # Fallback to top features
                            selected_features = combined_ranks.nlargest(max_features, 'avg_score').index.tolist()
                    
                    elif model_name in ['random_forest', 'xgboost']:
                        # Tree-based models benefit from their built-in feature importance
                        self.logger.info(f"Using model-based importance for {model_name}")
                        
                        try:
                            if model_name == 'random_forest':
                                base_model = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
                            else:
                                base_model = xgb.XGBClassifier(random_state=self.random_state)
                            
                            # Fit model
                            base_model.fit(X, y)
                            
                            # Select top features
                            features_with_importance = sorted(
                                zip(X.columns, base_model.feature_importances_),
                                key=lambda x: x[1], reverse=True
                            )
                            
                            selected_features = [f[0] for f in features_with_importance[:max_features]]
                        except Exception as e:
                            self.logger.warning(f"{model_name} feature selection failed: {str(e)}")
                            # Fallback to top features
                            selected_features = combined_ranks.nlargest(max_features, 'avg_score').index.tolist()
                    
                    elif model_name == 'neural_net':
                        # Remove neural network specific code and use generic approach
                        self.logger.info(f"Neural network model is no longer supported in v4.2.0, using generic selection approach")
                        selected_features = combined_ranks.nlargest(max_features, 'avg_score').index.tolist()
                    else:
                        # Fallback for any other model type
                        self.logger.info(f"Using generic approach for {model_name}")
                        selected_features = combined_ranks.nlargest(max_features, 'avg_score').index.tolist()
                    
                    # Ensure we have enough features
                    if len(selected_features) < 5:
                        self.logger.warning(f"Too few features selected for {model_name}, adding more")
                        additional = [f for f in combined_ranks.nlargest(max_features, 'avg_score').index.tolist() 
                                     if f not in selected_features]
                        selected_features.extend(additional[:max_features - len(selected_features)])
                    
                    self.logger.info(f"Selected {len(selected_features)} features for {model_name}")
                    model_features[model_name] = selected_features
                    
                except Exception as e:
                    self.logger.error(f"Error selecting features for {model_name}: {str(e)}")
                    # Fallback to top features from the combined ranking
                    selected_features = combined_ranks.nlargest(max_features, 'avg_score').index.tolist()
                    model_features[model_name] = selected_features
                    self.logger.info(f"Using fallback features for {model_name}: {len(selected_features)} features")
            
            # Create a visualization of feature selection across models
            self.logger.info("Creating feature selection summary")
            try:
                all_selected_features = sorted(set(sum([features for features in model_features.values()], [])))
                feature_usage = pd.DataFrame(index=all_selected_features)
                
                for model, features in model_features.items():
                    feature_usage[model] = feature_usage.index.isin(features).astype(int)
                
                # Add total usage count
                feature_usage['total_models'] = feature_usage.sum(axis=1)
                feature_usage = feature_usage.sort_values('total_models', ascending=False)
                
                # Create heatmap
                plt.figure(figsize=(12, max(8, len(feature_usage) * 0.3)))
                sns.heatmap(feature_usage.drop('total_models', axis=1), cmap='viridis', 
                           linewidths=0.5, linecolor='gray', cbar=False)
                plt.title('Features Selected by Each Model')
                plt.tight_layout()
                plt.savefig(plot_dir / 'feature_selection_by_model.png')
                plt.close()
                
                # Save feature usage to CSV
                feature_usage.to_csv(self.output_dir / 'features' / 'feature_usage_by_model.csv')
                
            except Exception as e:
                self.logger.error(f"Error creating feature selection summary: {str(e)}")
            
            self.logger.info(f"Feature selection complete. Selected features for {len(model_features)} models.")
            return model_features
            
        except Exception as e:
            self.logger.error(f"Error in feature selection: {str(e)}")
            self.logger.error(traceback.format_exc())
            # Return a fallback with top 10 features for each model
            return {model: all_features[:min(10, len(all_features))] for model in model_types}
    
    def engineer_features(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """
        Engineer additional features to improve model performance.
        
        Args:
            df: Input DataFrame
            dataset_name: Name of the dataset being processed
            
        Returns:
            DataFrame with engineered features
        """
        self.logger.info(f"Engineering features for {dataset_name} dataset")
        
        # Make a copy to avoid modifying the original
        engineered_df = df.copy()
        
        # Find diabetes-related columns
        diabetes_cols = [col for col in df.columns if 'diabet' in col.lower()]
        self.logger.info(f"Found {len(diabetes_cols)} diabetes-related columns")
        
        # Create feature: diabetes risk score based on medications and diagnoses
        if 'diabetesMed' in engineered_df.columns:
            # Ensure diabetesMed is numeric (it should be 0/1 now)
            engineered_df['diabetesMed'] = pd.to_numeric(engineered_df['diabetesMed'], errors='coerce').fillna(0)
            engineered_df['diabetes_risk'] = engineered_df['diabetesMed']
            # Medication columns are already 0/1
            med_cols_to_check = ['metformin', 'glimepiride', 'glipizide', 'glyburide', 'pioglitazone', 'rosiglitazone', 'insulin']
            for med in med_cols_to_check:
                if med in engineered_df.columns:
                    # Ensure med column is numeric
                    engineered_df[med] = pd.to_numeric(engineered_df[med], errors='coerce').fillna(0)
                    engineered_df['diabetes_risk'] += engineered_df[med] # Already 0 or 1
            self.logger.info("Created 'diabetes_risk' feature.")
        else:
            engineered_df['diabetes_risk'] = 0 # Default if diabetesMed is missing
            logger.warning("Column 'diabetesMed' not found, 'diabetes_risk' might be inaccurate.")
        
        # Create feature: hospital visit intensity using age_numeric
        age_col_to_use = 'age_numeric' if 'age_numeric' in engineered_df.columns else 'age'
        if 'time_in_hospital' in engineered_df.columns and age_col_to_use in engineered_df.columns:
            # Ensure columns are numeric
            engineered_df[age_col_to_use] = pd.to_numeric(engineered_df[age_col_to_use], errors='coerce')
            engineered_df['time_in_hospital'] = pd.to_numeric(engineered_df['time_in_hospital'], errors='coerce')
            # Fill potential NaNs resulting from coercion before calculation
            engineered_df[age_col_to_use] = engineered_df[age_col_to_use].fillna(engineered_df[age_col_to_use].median()) # Or mean
            engineered_df['time_in_hospital'] = engineered_df['time_in_hospital'].fillna(0)
            
            engineered_df['age_hospital_risk'] = engineered_df[age_col_to_use] * engineered_df['time_in_hospital']
            self.logger.info(f"Created 'age_hospital_risk' feature using '{age_col_to_use}'.")
        else:
             engineered_df['age_hospital_risk'] = 0 # Default
             logger.warning(f"Required columns ('time_in_hospital' or '{age_col_to_use}') not found for 'age_hospital_risk'.")
        
        # Create feature: has diabetes tests (A1Cresult column might be dropped)
        has_tests = False
        engineered_df['has_diabetes_tests'] = 0 # Initialize
        if 'A1Cresult' in engineered_df.columns:
            engineered_df['has_diabetes_tests'] = engineered_df['has_diabetes_tests'] | (engineered_df['A1Cresult'] != 'None').astype(int)
            has_tests = True
        # Glucose test column name might vary, check common names
        glucose_col = None
        for col in ['max_glu_serum', 'glucose_test']: # max_glu_serum might also be dropped
            if col in engineered_df.columns:
                glucose_col = col
                break
        if glucose_col:
            engineered_df['has_diabetes_tests'] = engineered_df['has_diabetes_tests'] | (engineered_df[glucose_col] != 'None').astype(int) 
            has_tests = True
        if has_tests:
            self.logger.info("Created 'has_diabetes_tests' feature.")
        else:
            logger.warning("Relevant columns ('A1Cresult', 'max_glu_serum') not found for 'has_diabetes_tests'. Feature set to 0.")

        # Ensure columns are numeric before calculations
        numeric_cols_needed = ['num_procedures', 'time_in_hospital', 'number_inpatient', 
                               'total_visits', 'num_medications', 'number_emergency']
        for col in numeric_cols_needed:
            if col in engineered_df.columns:
                engineered_df[col] = pd.to_numeric(engineered_df[col], errors='coerce').fillna(0)
            else:
                logger.warning(f"Column '{col}' needed for engineering not found. Creating with zeros.")
                engineered_df[col] = 0

        # Create feature: procedures per day
        engineered_df['procedures_per_day'] = engineered_df['num_procedures'] / engineered_df['time_in_hospital'].clip(lower=1)
        self.logger.info("Created 'procedures_per_day' feature.")

        # Create feature: inpatient ratio 
        engineered_df['inpatient_ratio'] = engineered_df['number_inpatient'] / engineered_df['total_visits'].clip(lower=1)
        self.logger.info("Created 'inpatient_ratio' feature.")
        
        # Create feature: medications per day
        engineered_df['meds_per_day'] = engineered_df['num_medications'] / engineered_df['time_in_hospital'].clip(lower=1)
        self.logger.info("Created 'meds_per_day' feature.")

        # Create feature: age medication risk using age_numeric
        if age_col_to_use in engineered_df.columns and 'num_medications' in engineered_df.columns:
             # Already ensured columns are numeric and filled NaNs
             engineered_df['age_medication_risk'] = engineered_df[age_col_to_use] * engineered_df['num_medications']
             self.logger.info(f"Created 'age_medication_risk' feature using '{age_col_to_use}'.")
        else:
             engineered_df['age_medication_risk'] = 0 # Default
             logger.warning(f"Required columns ('{age_col_to_use}' or 'num_medications') not found for 'age_medication_risk'.")

        # Create feature: emergency visit ratio
        engineered_df['emergency_ratio'] = engineered_df['number_emergency'] / engineered_df['total_visits'].clip(lower=1)
        self.logger.info("Created 'emergency_ratio' feature.")

        # Identify new features
        new_features = set(engineered_df.columns) - set(df.columns)
        # Ensure all new features are actually new before logging
        actually_new = [f for f in new_features if f not in df.columns]
        if actually_new:
            self.logger.info(f"Created {len(actually_new)} new engineered features: {', '.join(sorted(actually_new))}")
        else:
            self.logger.info("No new features were added in this step (might already exist or columns were missing).")
        
        # Plot engineered feature distributions for understanding
        if actually_new and len(df) > 20:
            self._plot_engineered_features_distribution(engineered_df, set(actually_new), dataset_name)
        
        # ===============================================================
        # == ADD NEW FEATURE ENGINEERING LOGIC BELOW THIS LINE ==
        # ===============================================================
        #
        # Example:
        # engineered_df['new_feature'] = engineered_df['existing_feature_1'] * engineered_df['existing_feature_2']
        # self.logger.info("Created 'new_feature'.")
        #
        # ===============================================================
        
        return engineered_df

    def _plot_engineered_features_distribution(self, df: pd.DataFrame, new_features: set, dataset_name: str):
        """Plot distributions of newly engineered features."""
        if not new_features:
            return
            
        feature_dir = self.output_dir / 'features' / dataset_name / 'engineered'
        feature_dir.mkdir(parents=True, exist_ok=True)
        
        # Create a multi-panel figure for all new features
        n_features = len(new_features)
        n_cols = min(3, n_features)
        n_rows = (n_features + n_cols - 1) // n_cols
        
        # Increase figure size to avoid tight_layout warnings
        plt.figure(figsize=(n_cols * 6, n_rows * 5))  # Increased figure size
        
        for i, feature in enumerate(sorted(new_features)):
            try:
                plt.subplot(n_rows, n_cols, i + 1)
                
                # Handle different feature types
                if df[feature].nunique() <= 10:  # Categorical-like
                    sns.countplot(y=df[feature])
                    plt.title(f"Distribution of {feature}")
                else:  # Continuous
                    sns.histplot(df[feature].dropna(), kde=True)
                    plt.title(f"Distribution of {feature}")
                    plt.xlabel(feature)
            except Exception as e:
                self.logger.warning(f"Error plotting feature {feature}: {str(e)}")
                # Create an empty subplot with error message
                plt.text(0.5, 0.5, f"Error plotting {feature}", ha='center', va='center')
                plt.title(f"Error: {feature}")
        
        # Adjust the layout with more padding
        plt.subplots_adjust(hspace=0.5, wspace=0.4)  # Use this instead of tight_layout
        plt.savefig(feature_dir / f'engineered_features_distribution.png')
        plt.close()
        
        # Also create correlation heatmap for the new features - only for numeric columns
        try:
            # Filter to only numeric features to avoid correlation errors
            numeric_features = []
            for feature in new_features:
                try:
                    # Check if feature is numeric or can be converted to numeric
                    pd.to_numeric(df[feature], errors='raise')
                    numeric_features.append(feature)
                except (ValueError, TypeError):
                    self.logger.warning(f"Skipping non-numeric feature in correlation: {feature}")
            
            # Only create correlation matrix if we have multiple numeric features
            if len(numeric_features) > 1:
                self.logger.info(f"Creating correlation matrix for {len(numeric_features)} numeric features")
                plt.figure(figsize=(10, 8))
                correlation = df[numeric_features].corr()
                mask = np.triu(np.ones_like(correlation, dtype=bool))
                sns.heatmap(correlation, mask=mask, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
                plt.title(f"Correlation Between Engineered Features")
                # Adjust margins to ensure labels fit
                plt.tight_layout(pad=2.0)  # Increase padding
                plt.savefig(feature_dir / f'engineered_features_correlation.png')
                plt.close()
            else:
                self.logger.info("Not enough numeric features for correlation matrix")
        except Exception as e:
            self.logger.error(f"Error creating correlation heatmap: {str(e)}")
            self.logger.error(traceback.format_exc())
    
    def analyze_feature_correlations(self, df: pd.DataFrame, threshold: float = 0.8) -> Dict[str, List[str]]:
        """
        Analyze feature correlations to identify redundant features.
        
        Args:
            df: DataFrame containing features
            threshold: Correlation threshold for identifying redundant features
            
        Returns:
            Dictionary of feature groups with high correlations
        """
        self.logger.info(f"Analyzing feature correlations with threshold {threshold}")
        
        # Calculate correlation matrix for numeric features
        numeric_df = df.select_dtypes(include=['number'])
        correlation = numeric_df.corr().abs()
        
        # Create a mask for the upper triangle
        mask = np.triu(np.ones_like(correlation, dtype=bool))
        correlation_masked = correlation.mask(mask)
        
        # Find feature pairs with correlations above threshold
        high_correlation_pairs = {}
        for col in correlation.columns:
            high_corr = correlation_masked[col][correlation_masked[col] > threshold].index.tolist()
            if high_corr:
                high_correlation_pairs[col] = high_corr
        
        # Visualize correlation matrix
        plt.figure(figsize=(14, 12))
        sns.heatmap(correlation, mask=mask, cmap='coolwarm', vmin=-1, vmax=1, center=0,
                   square=True, linewidths=.5, annot=False)
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'feature_correlation_matrix.png')
        plt.close()
        
        # Save high correlation pairs
        if high_correlation_pairs:
            with open(self.output_dir / 'features' / 'high_correlation_features.json', 'w') as f:
                json.dump(high_correlation_pairs, f, indent=2)
            
            self.logger.info(f"Found {len(high_correlation_pairs)} features with high correlations")
            for feature, correlated in high_correlation_pairs.items():
                self.logger.info(f"Feature '{feature}' is highly correlated with: {', '.join(correlated)}")
        else:
            self.logger.info(f"No features with correlation above {threshold} found")
        
        return high_correlation_pairs
    
    def reduce_multicollinearity(self, df: pd.DataFrame, target_columns: List[str], correlation_threshold: float = 0.8) -> pd.DataFrame:
        """
        Remove features with high multicollinearity while retaining the most important ones.
        
        Args:
            df: DataFrame containing features and target columns
            target_columns: List of target column names
            correlation_threshold: Threshold for considering features as highly correlated
            
        Returns:
            DataFrame with reduced multicollinearity
        """
        self.logger.info(f"Reducing multicollinearity with threshold {correlation_threshold}")
        
        # Separate features from targets
        X = df.drop(columns=[col for col in target_columns if col in df.columns])
        y = df[target_columns[0]] if target_columns[0] in df.columns else None
        
        if y is None:
            self.logger.warning(f"Target column {target_columns[0]} not found in dataframe")
            return df
        
        # Get numeric features only for correlation analysis
        numeric_features = X.select_dtypes(include=['number']).columns.tolist()
        if not numeric_features:
            self.logger.warning("No numeric features found for correlation analysis")
            return df
        
        # Calculate correlation matrix
        correlation = X[numeric_features].corr().abs()
        
        # Get feature importance for numeric features
        try:
            rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
            rf.fit(X[numeric_features], y)
            importances = pd.Series(rf.feature_importances_, index=numeric_features)
        except Exception as e:
            self.logger.warning(f"Couldn't compute feature importance, using variance instead: {e}")
            importances = X[numeric_features].var()
        
        # Find pairs of features with high correlation
        features_to_drop = []
        
        # Create an upper triangle mask
        mask = np.triu(np.ones_like(correlation, dtype=bool))
        
        # For each pair of correlated features
        for i in range(len(correlation.columns)):
            for j in range(i+1, len(correlation.columns)):
                if correlation.iloc[i, j] >= correlation_threshold:
                    feat_i, feat_j = correlation.columns[i], correlation.columns[j]
                    # Keep the feature with higher importance
                    if importances[feat_i] < importances[feat_j]:
                        if feat_i not in features_to_drop:
                            features_to_drop.append(feat_i)
                    else:
                        if feat_j not in features_to_drop:
                            features_to_drop.append(feat_j)
        
        if features_to_drop:
            self.logger.info(f"Dropping {len(features_to_drop)} features due to multicollinearity: {', '.join(features_to_drop)}")
            
            # Create a new dataframe without the dropped features
            reduced_df = df.drop(columns=features_to_drop)
            
            # Add back target columns if they were inadvertently dropped
            for col in target_columns:
                if col in df.columns and col not in reduced_df.columns:
                    reduced_df[col] = df[col]
            
            return reduced_df
        else:
            self.logger.info("No features needed to be dropped for multicollinearity")
            return df
    
    def create_optimized_datasets(self, df: pd.DataFrame, model_features: Dict[str, List[str]], 
                                 target_columns: List[str], dataset_name: str = "processed") -> None:
        """
        Create model-specific datasets with optimal features for each model.
        
        Args:
            df: DataFrame containing the full dataset
            model_features: Dictionary mapping model names to their optimal feature lists
            target_columns: List of target column names
            dataset_name: Name of the dataset for saving files
        """
        self.logger.info(f"Creating optimized datasets for {len(model_features)} models")
        
        # Ensure output directory exists
        output_dir = self.data_dir / 'optimized'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Filter target columns based on binary_classification setting
        if self.binary_classification:
            # Keep only binary classification columns
            valid_target_columns = [col for col in target_columns if col in ['less_than_30day', 'not_readmitted']]
        else:
            valid_target_columns = target_columns
            
        self.logger.info(f"Using target columns for optimized datasets: {valid_target_columns}")
        
        # Get target columns that exist in the dataframe
        existing_targets = [col for col in valid_target_columns if col in df.columns]
        
        if not existing_targets:
            self.logger.error(f"No target columns found in dataframe: {valid_target_columns}")
            return
        
        # Get the top n_features features sorted by importance if available
        top_features = None
        if hasattr(self, 'feature_importance') and self.feature_importance is not None:
            top_features = self.feature_importance.sort_values('importance', ascending=False)['feature'].head(self.n_features).tolist()
            self.logger.info(f"Using top {self.n_features} features sorted by importance")
        
        # Create and save datasets for each model
        for model_name, features in model_features.items():
            if not features:
                self.logger.warning(f"No features selected for {model_name}, skipping dataset creation")
                continue
                
            try:
                # If we have top features, use them instead of model-specific features
                if top_features:
                    # Ensure all top features are in the dataframe
                    valid_features = [f for f in top_features if f in df.columns]
                    model_df = df[valid_features + existing_targets].copy()
                    self.logger.info(f"Created dataset for {model_name} with top {self.n_features} features")
                else:
                    # Otherwise use model-specific features
                    model_df = df[features + existing_targets].copy()
                    self.logger.info(f"Created dataset for {model_name} with {len(features)} model-specific features")
                
                # Save to CSV
                output_path = output_dir / f"{dataset_name}_{model_name}_optimized.csv"
                model_df.to_csv(output_path, index=False)
                
                self.logger.info(f"Saved optimized dataset: {output_path}")
                
                # Create train/val/test splits
                self.logger.info(f"Creating train/val/test splits for {model_name}")
                
                # First split off the test set
                train_val_df, test_df = train_test_split(
                    model_df,
                    test_size=self.test_size,
                    random_state=self.random_state,
                    stratify=model_df[existing_targets[0]] if existing_targets else None
                )
                
                # Then split the train_val set into train and validation
                val_size_adjusted = self.validation_size / (self.train_size + self.validation_size)
                
                train_df, val_df = train_test_split(
                    train_val_df,
                    test_size=val_size_adjusted,
                    random_state=self.random_state,
                    stratify=train_val_df[existing_targets[0]] if existing_targets else None
                )
                
                # Save splits
                train_df.to_csv(output_dir / f"{dataset_name}_{model_name}_train.csv", index=False)
                val_df.to_csv(output_dir / f"{dataset_name}_{model_name}_val.csv", index=False)
                test_df.to_csv(output_dir / f"{dataset_name}_{model_name}_test.csv", index=False)
                
                self.logger.info(f"Created splits for {model_name}: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
                
            except Exception as e:
                self.logger.error(f"Error creating optimized dataset for {model_name}: {str(e)}")
                self.logger.error(traceback.format_exc())
    
    def run_enhanced_pipeline(self, input_file: str | Path, dataset_name: str) -> Optional[DataSplit]:
        """Run the enhanced feature pipeline including EDA, feature engineering, encoding, feature selection, 
        and multicollinearity reduction."""
        try:
            self.logger.info(f"Running enhanced feature pipeline for dataset {dataset_name}...")
            
            # Reset scaler for new dataset to avoid cross-dataset issues
            if hasattr(self, 'scaler'):
                self.scaler = None
                
            # Load data
            df = self.load_data(input_file)
            
            # Perform EDA if there's sufficient data
            if len(df) > 20:  # Skip for very small datasets
                self.perform_eda(df, dataset_name)
                
            # Skip feature engineering if data is already engineered
            if 'eng_data' in dataset_name:
                self.logger.info("Skipping feature engineering as data is already engineered.")
                engineered_df = df
            else:
                # Engineer features
                engineered_df = self.engineer_features(df, dataset_name)
                
            # Try to encode features, handling any errors
            try:
                encoded_df = self.encode_features(engineered_df)
            except Exception as e:
                self.logger.error(f"Error in feature encoding for dataset {dataset_name}: {str(e)}")
                # Use original dataframe if encoding fails
                encoded_df = engineered_df
                # If encoding failed, we'll need to do a basic encoding for target
                if 'readmitted' in encoded_df.columns:
                    # Do a simple encoding of the target
                    encoded_df['less_than_30day'] = (encoded_df['readmitted'] == '<30').astype(int)
                    if not self.binary_classification:
                        encoded_df['more_than_30day'] = (encoded_df['readmitted'] == '>30').astype(int)  
                    encoded_df['not_readmitted'] = (encoded_df['readmitted'] == 'NO').astype(int)
                    encoded_df = encoded_df.drop('readmitted', axis=1)
                
            # Try feature selection 
            try:
                # Set target columns based on binary_classification setting
                if self.binary_classification:
                    target_columns = ['less_than_30day', 'not_readmitted']
                    self.logger.info("Using binary classification target columns")
                else:
                    target_columns = ['less_than_30day', 'more_than_30day', 'not_readmitted']
                    self.logger.info("Using multi-class classification target columns")
                
                important_features_df, selected_features = self.select_features(encoded_df, dataset_name=dataset_name)
                
                # Feature importance is already saved by the select_features method
                
                # Plot feature importance
                plt.figure(figsize=(12, 10))
                plt.barh(self.feature_importance['feature'][:25], self.feature_importance['importance'][:25])
                plt.title(f'Feature Importance for {dataset_name}')
                plt.tight_layout()
                plt.savefig(self.output_dir / 'features' / f"{dataset_name}_feature_importance.png")
                plt.close()
                
                # Reduce multicollinearity from selected features
                reduced_df = self.reduce_multicollinearity(
                    encoded_df[selected_features + target_columns], 
                    target_columns=target_columns
                )
                
                # For each model type (classification algorithms)
                model_features = self.select_optimal_features(
                    reduced_df, 
                    target_columns=target_columns,
                    model_types=['rf', 'lr', 'xgb'],
                    cv_folds=5,
                    max_features=20
                )
                
                # Create optimized datasets for each model
                self.create_optimized_datasets(reduced_df, model_features, target_columns, dataset_name)
                
                # Split data 
                data_split = self.split_data(reduced_df, dataset_name)
                
                # Scale the data splits
                scaled_split = self.scale_data(data_split, dataset_name)
                
                return scaled_split
                
            except Exception as e:
                self.logger.error(f"Error in feature selection for dataset {dataset_name}: {str(e)}")
                # If feature selection fails, continue with all features
                self.logger.warning(f"Feature selection failed, continuing with all features for {dataset_name}")
                
                # Create a basic feature importance if it doesn't exist
                if not hasattr(self, 'feature_importance') or self.feature_importance is None:
                    feature_cols = [col for col in encoded_df.columns if col not in ['less_than_30day', 'more_than_30day', 'not_readmitted', 'readmitted']]
                    self.feature_importance = pd.DataFrame({
                        'feature': feature_cols,
                        'importance': [1.0] * len(feature_cols)  # Assign equal importance if we can't calculate it
                    }).sort_values('importance', ascending=False)
                    self.logger.warning("Created placeholder feature importance with equal weights")
                
                # Split the data with all features
                data_split = self.split_data(encoded_df, dataset_name)
                
                # Try to scale the data splits
                try:
                    scaled_split = self.scale_data(data_split, dataset_name)
                    return scaled_split
                except Exception as e:
                    self.logger.error(f"Error in data scaling for dataset {dataset_name}: {str(e)}")
                    return data_split
                
        except Exception as e:
            self.logger.error(f"Error in enhanced feature pipeline for dataset {dataset_name}: {str(e)}")
            tb = traceback.format_exc()
            self.logger.error(tb)
            return None

    def process_data(
        self,
        diabetic_data_path: Optional[Union[str, Path]] = None,
        synthetic_data_path: Optional[Union[str, Path]] = None,
        synthetic_drift_path: Optional[Union[str, Path]] = None,
        synthetic_no_inpatient_path: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None
    ) -> bool:
        """
        Process multiple datasets through the feature pipeline.
        
        Args:
            diabetic_data_path: Path to the engineered diabetic dataset
            synthetic_data_path: Path to the engineered synthetic dataset
            synthetic_drift_path: Path to the engineered synthetic drift dataset
            synthetic_no_inpatient_path: Path to the engineered synthetic dataset without inpatient information
            output_dir: Output directory
            
        Returns:
            bool: True if all datasets were processed successfully, False otherwise
        """
        try:
            # Setup paths
            dataset_paths = {
                "dia_eng_data": str(DATA_DIR / "dia_eng_data.csv"),
                "dia_eng_data_drift": str(DATA_DIR / "dia_eng_data_drift.csv")
            }
            
            # Override with provided paths if any
            if diabetic_data_path:
                dataset_paths["dia_eng_data"] = str(diabetic_data_path)
            if synthetic_data_path and synthetic_data_path.lower() != 'none':
                dataset_paths["syn_eng_data"] = str(synthetic_data_path)
            if synthetic_drift_path and synthetic_drift_path.lower() != 'none':
                dataset_paths["syn_eng_data_drift"] = str(synthetic_drift_path)
            if synthetic_no_inpatient_path and synthetic_no_inpatient_path.lower() != 'none':
                dataset_paths["syn_eng_data_no_inpatient"] = str(synthetic_no_inpatient_path)
            
            if output_dir:
                self.output_dir = Path(output_dir)
            
            # Create necessary directories
            os.makedirs(self.output_dir, exist_ok=True)
            os.makedirs(self.output_dir / 'features', exist_ok=True)
            os.makedirs(self.output_dir / 'models', exist_ok=True)
            
            # Filter out datasets with None paths
            datasets_to_process = [key for key, path in dataset_paths.items() if path is not None]
            self.logger.info(f"Datasets to process: {datasets_to_process}")
            
            # Skip processing if no datasets are specified
            if not datasets_to_process:
                self.logger.warning("No datasets specified for processing.")
                return False
                
            self.logger.info("Starting feature pipeline processing for all datasets from data_eng_pipeline")
            
            # Dictionary to store processed datasets
            processed_datasets = {}
            success = True
            
            # Process each dataset
            for dataset_name in datasets_to_process:
                try:
                    self.logger.info(f"Processing dataset: {dataset_name} from path: {dataset_paths[dataset_name]}")
                    data_split = self.run_enhanced_pipeline(dataset_paths[dataset_name], dataset_name=dataset_name)
                    
                    if data_split:
                        processed_datasets[dataset_name] = data_split
                    else:
                        self.logger.error(f"Feature pipeline failed for dataset: {dataset_name}")
                        success = False
                        
                except Exception as e:
                    self.logger.error(f"Error processing dataset {dataset_name}: {str(e)}")
                    traceback.print_exc()
                    success = False
                    
            # Create a summary of the processed datasets
            if processed_datasets:
                self._create_datasets_summary(processed_datasets)
                
            if not success:
                self.logger.error("Feature pipeline failed for one or more datasets.")
                
            return success
                
        except Exception as e:
            self.logger.error(f"Error in feature pipeline: {str(e)}")
            traceback.print_exc()
            return False

    def _create_datasets_summary(self, processed_datasets: Dict[str, DataSplit]):
        """Create and save a summary of all processed datasets.
        
        Args:
            processed_datasets: Dictionary mapping dataset names to their DataSplit objects
        """
        try:
            # Create a summary dictionary
            summary = {
                "datasets": {},
                "processing_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "feature_pipeline_version": "2.0.0"
            }
            
            # Gather statistics for each dataset
            for dataset_name, data_split in processed_datasets.items():
                if data_split is None:
                    continue
                    
                dataset_summary = {
                    "train_samples": len(data_split.train),
                    "validation_samples": len(data_split.validation),
                    "test_samples": len(data_split.test),
                    "total_samples": len(data_split.train) + len(data_split.validation) + len(data_split.test),
                    "features_count": len(data_split.train.columns),
                    "feature_names": data_split.train.columns.tolist()
                }
                
                # Add target distribution if available
                target_cols = ['less_than_30day', 'more_than_30day', 'not_readmitted', 'readmitted']
                for col in target_cols:
                    if col in data_split.train.columns:
                        dataset_summary[f"{col}_distribution"] = data_split.train[col].value_counts().to_dict()
                
                summary["datasets"][dataset_name] = dataset_summary
            
            # Save summary to JSON
            with open(self.output_dir / 'datasets_summary.json', 'w') as f:
                json.dump(summary, f, indent=2)
                
            self.logger.info(f"Created summary report for {len(processed_datasets)} datasets")
            
            # Create a visual summary
            if processed_datasets:
                plt.figure(figsize=(12, 8))
                datasets = list(processed_datasets.keys())
                train_samples = [len(split.train) if split else 0 for split in processed_datasets.values()]
                val_samples = [len(split.validation) if split else 0 for split in processed_datasets.values()]
                test_samples = [len(split.test) if split else 0 for split in processed_datasets.values()]
                
                x = np.arange(len(datasets))
                width = 0.25
                
                plt.bar(x - width, train_samples, width, label='Train')
                plt.bar(x, val_samples, width, label='Validation')
                plt.bar(x + width, test_samples, width, label='Test')
                
                plt.xlabel('Dataset')
                plt.ylabel('Number of Samples')
                plt.title('Dataset Sizes')
                plt.xticks(x, datasets)
                plt.legend()
                
                plt.tight_layout()
                plt.savefig(self.plots_dir / 'datasets_summary.png')
                plt.close()
                
        except Exception as e:
            self.logger.error(f"Error creating datasets summary: {e}")

    def split_data(self, df: pd.DataFrame, dataset_name: str) -> DataSplit:
        """
        Split data into train, validation, and test sets.
        
        Args:
            df: Input DataFrame
            dataset_name: Name of the dataset being processed
            
        Returns:
            DataSplit object containing train, validation, and test DataFrames
        """
        self.logger.info(f"Splitting {dataset_name} data: train={self.train_size}, val={self.validation_size}, test={self.test_size}")
        
        # Find target columns
        target_cols = []
        for col in ['less_than_30day', 'more_than_30day', 'not_readmitted', 'readmitted']:
            if col in df.columns:
                target_cols.append(col)
                
        self.logger.info(f"Using target columns: {target_cols}")
        
        # Ensure we only have top n_features features sorted by importance
        if hasattr(self, 'feature_importance') and self.feature_importance is not None:
            try:
                # Get the top n_features feature names sorted by importance that exist in the DataFrame
                top_feature_names = []
                remaining = self.n_features
                
                for feature in self.feature_importance['feature']:
                    # Skip 'age' column, preferring 'age_numeric' if available
                    if feature == 'age':
                        self.logger.info("Skipping 'age' feature, preferring 'age_numeric' instead")
                        continue
                        
                    if feature in df.columns:
                        top_feature_names.append(feature)
                        remaining -= 1
                        
                    if remaining <= 0:
                        break
                
                # If we don't have enough features, add remaining columns
                if len(top_feature_names) < self.n_features:
                    self.logger.warning(f"Only found {len(top_feature_names)} features from importance ranking, adding more features")
                    # Exclude age, target columns, and already selected features
                    exclude_cols = target_cols + top_feature_names + ['age']
                    additional_features = [col for col in df.columns if col not in exclude_cols]
                    top_feature_names.extend(additional_features[:self.n_features-len(top_feature_names)])
                
                # Filter dataframe to include only top features plus target columns
                use_columns = top_feature_names + target_cols
                self.logger.info(f"Using {len(top_feature_names)} top features sorted by importance")
                
                # Safety check to make sure all columns exist
                missing_cols = [col for col in use_columns if col not in df.columns]
                if missing_cols:
                    self.logger.warning(f"Columns missing from DataFrame: {missing_cols}")
                    use_columns = [col for col in use_columns if col in df.columns]
                
                df = df[use_columns]
            except Exception as e:
                self.logger.error(f"Error filtering to top features: {str(e)}")
                self.logger.error(traceback.format_exc())
                self.logger.warning("Using all available features instead")
        else:
            self.logger.warning("Feature importance not available for filtering to top features.")
        
        # Identify target for stratification
        stratify_col = None
        for col in ['less_than_30day', 'readmitted']:
            if col in df.columns:
                stratify_col = df[col]
                self.logger.info(f"Using {col} for stratified splits")
                break
        
        # First split into train and temp (validation + test)
        train_df, temp_df = train_test_split(
            df, 
            test_size=self.validation_size + self.test_size,
            random_state=self.random_state,
            stratify=stratify_col
        )
        
        # Then split temp into validation and test
        relative_test_size = self.test_size / (self.validation_size + self.test_size)
        
        # Recalculate stratify column for second split
        if stratify_col is not None:
            temp_stratify = None
            for col in ['less_than_30day', 'readmitted']:
                if col in temp_df.columns:
                    temp_stratify = temp_df[col]
                    break
        else:
            temp_stratify = None
        
        validation_df, test_df = train_test_split(
            temp_df,
            test_size=relative_test_size,
            random_state=self.random_state,
            stratify=temp_stratify
        )
        
        # Log split sizes
        self.logger.info(f"Train set: {len(train_df)} samples ({len(train_df)/len(df):.2%})")
        self.logger.info(f"Validation set: {len(validation_df)} samples ({len(validation_df)/len(df):.2%})")
        self.logger.info(f"Test set: {len(test_df)} samples ({len(test_df)/len(df):.2%})")
        
        # Save the split data
        output_dir = self.output_dir / 'features' / dataset_name
        os.makedirs(output_dir, exist_ok=True)
        
        train_df.to_csv(output_dir / 'train.csv', index=False)
        validation_df.to_csv(output_dir / 'validation.csv', index=False)
        test_df.to_csv(output_dir / 'test.csv', index=False)
        
        return DataSplit(train=train_df, validation=validation_df, test=test_df)

    def scale_data(self, data_split: DataSplit, dataset_name: str) -> DataSplit:
        """
        Scale numerical features using StandardScaler, excluding binary/indicator columns.
        
        Args:
            data_split: DataSplit object containing train, validation, and test DataFrames
            dataset_name: Name of the dataset being processed
            
        Returns:
            DataSplit object with scaled numerical features
        """
        self.logger.info(f"Scaling numerical features for {dataset_name}... (excluding binary/indicators)")
        
        # Create copies to avoid modifying the original
        train_df = data_split.train.copy()
        validation_df = data_split.validation.copy()
        test_df = data_split.test.copy()
        
        # Define target and known binary/indicator columns to exclude from scaling
        target_columns = TARGET_COLUMNS # Use constant from training_pipeline
        # Add known binarized medication columns
        medication_cols = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 
                           'glimepiride', 'acetohexamide', 'glipizide', 'glyburide', 
                           'tolbutamide', 'pioglitazone', 'rosiglitazone', 'acarbose', 
                           'miglitol', 'troglitazone', 'tolazamide', 'insulin', 
                           'glyburide-metformin', 'glipizide-metformin', 
                           'glimepiride-pioglitazone', 'metformin-rosiglitazone', 
                           'metformin-pioglitazone', 'change', 'diabetesMed']
        # Also exclude other potential indicators created during engineering
        indicator_cols = ['less_than_30day', 'more_than_30day', 'not_readmitted', 'has_diabetes_tests']
        
        cols_to_exclude = set(target_columns + medication_cols + indicator_cols)
        
        # Identify numerical columns (excluding those in cols_to_exclude)
        all_numerical_columns = train_df.select_dtypes(include=[np.number]).columns
        numerical_columns_to_scale = [col for col in all_numerical_columns if col not in cols_to_exclude]
        
        # Further exclude columns that only have 2 unique values (likely binary)
        binary_like_cols = []
        for col in numerical_columns_to_scale:
            if train_df[col].nunique(dropna=False) <= 2:
                binary_like_cols.append(col)
                
        if binary_like_cols:
            self.logger.info(f"Excluding binary-like columns from scaling: {binary_like_cols}")
            numerical_columns_to_scale = [col for col in numerical_columns_to_scale if col not in binary_like_cols]

        if numerical_columns_to_scale:
            self.logger.info(f"Scaling {len(numerical_columns_to_scale)} numerical features.")
            # Initialize scaler if not already done
            scaler = StandardScaler()
            
            # Fit on training data only
            # Ensure data is purely numeric and handle potential NaNs before fitting/transforming
            X_train_to_scale = train_df[numerical_columns_to_scale].fillna(train_df[numerical_columns_to_scale].mean())
            scaler.fit(X_train_to_scale)
            
            # Transform all datasets, handling potential NaNs in val/test
            train_df[numerical_columns_to_scale] = scaler.transform(X_train_to_scale) # Use already filled data
            
            X_val_to_scale = validation_df[numerical_columns_to_scale].fillna(train_df[numerical_columns_to_scale].mean()) # Use train mean for val
            validation_df[numerical_columns_to_scale] = scaler.transform(X_val_to_scale)
            
            X_test_to_scale = test_df[numerical_columns_to_scale].fillna(train_df[numerical_columns_to_scale].mean()) # Use train mean for test
            test_df[numerical_columns_to_scale] = scaler.transform(X_test_to_scale)
            
            # Save the scaler model
            scaler_dir = self.output_dir / 'models'
            scaler_dir.mkdir(parents=True, exist_ok=True)
            scaler_path = scaler_dir / f"{dataset_name}_scaler.joblib"
            joblib.dump(scaler, scaler_path)
            self.logger.info(f"Scaler saved to {scaler_path}")
        else:
            self.logger.warning(f"No numerical columns found to scale for {dataset_name} after exclusions.")
        
        return DataSplit(train=train_df, validation=validation_df, test=test_df)

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Feature Pipeline for Diabetic Readmission Prediction')
    parser.add_argument('--diabetic-data', type=str, default=str(DATA_DIR / "dia_eng_data.csv"),
                      help='Path to the engineered diabetic dataset')
    parser.add_argument('--synthetic-data', type=str, default='none',
                      help='Path to the engineered synthetic dataset (default: none)')
    parser.add_argument('--synthetic-drift-data', type=str, default='none',
                      help='Path to the engineered synthetic drift dataset (default: none)')
    parser.add_argument('--synthetic-no-inpatient-data', type=str, default='none',
                      help='Path to the engineered synthetic dataset without inpatient information (default: none)')
    parser.add_argument('--output-dir', type=str, default='output',
                      help='Directory to save outputs')
    parser.add_argument('--datasets', type=str, default='diabetic',
                      help='Comma-separated list of datasets to process: diabetic, diabetic-drift, synthetic, synthetic-drift, synthetic-no-inpatient, or all')
    parser.add_argument('--profile', action='store_true',
                      help='Enable profiling with cProfile and memory profiling')
    parser.add_argument('--verbose', action='store_true',
                      help='Enable verbose logging')
    parser.add_argument('--n-features', type=int, default=7,
                      help='Number of features to select (default: 7)')
    parser.add_argument('--binary-classification', '-bc', action='store_true',
                      help='Use binary classification (treat >30 days as not readmitted)')

    args = parser.parse_args()
    
    print("Starting feature_pipeline.py main function")
    print(f"Arguments parsed: {args}")
    
    # Setup logging - only configure the root logger if we need it
    log_dir = Path(args.output_dir) / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f'feature_pipeline_{timestamp}.log'
    
    # Set up a local logger for main() function only, with a unique name
    main_logger = logging.getLogger(f"{__name__}.main")
    main_logger.setLevel(logging.INFO)
    
    # Clear any existing handlers
    if main_logger.handlers:
        for handler in main_logger.handlers:
            main_logger.removeHandler(handler)
    
    # Add handlers
    file_handler = logging.FileHandler(log_file)
    console_handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    main_logger.addHandler(file_handler)
    main_logger.addHandler(console_handler)
    
    # Prevent propagation to avoid duplicate logs
    main_logger.propagate = False
    
    # Create main pipeline instance
    print("Creating main pipeline instance")
    pipeline = FeaturePipeline(
        output_dir=args.output_dir, 
        n_features=args.n_features,
        binary_classification=args.binary_classification
    )
    
    print("About to process datasets")
    
    # Determine which datasets to process
    selected_datasets = args.datasets.lower().split(',')
    if 'all' in selected_datasets:
        selected_datasets = ['diabetic', 'diabetic-drift', 'synthetic', 'synthetic-drift', 'synthetic-no-inpatient']
    
    # Map dataset names to dataset paths
    dataset_paths = {
        'diabetic': args.diabetic_data, 
        'diabetic-drift': args.synthetic_drift_data,  # Note: This actually maps to dia_eng_data_drift
        'synthetic': args.synthetic_data,
        'synthetic-drift': args.synthetic_drift_data,
        'synthetic-no-inpatient': args.synthetic_no_inpatient_data
    }
    
    # Process diabetic dataset
    diabetic_data_path = args.diabetic_data if 'diabetic' in selected_datasets else None
    diabetic_drift_path = args.synthetic_drift_data if 'diabetic-drift' in selected_datasets else None
    synthetic_data_path = args.synthetic_data if 'synthetic' in selected_datasets and args.synthetic_data.lower() != 'none' else None
    synthetic_drift_path = args.synthetic_drift_data if 'synthetic-drift' in selected_datasets and args.synthetic_drift_data.lower() != 'none' else None
    synthetic_no_inpatient_path = args.synthetic_no_inpatient_data if 'synthetic-no-inpatient' in selected_datasets and args.synthetic_no_inpatient_data.lower() != 'none' else None
    
    # Process data
    print(f"Processing data with selected datasets: {', '.join(selected_datasets)}")
    success = pipeline.process_data(
        diabetic_data_path=diabetic_data_path,
        synthetic_data_path=synthetic_data_path,
        synthetic_drift_path=diabetic_drift_path,  # Note: This maps to dia_eng_data_drift
        synthetic_no_inpatient_path=synthetic_no_inpatient_path,
        output_dir=args.output_dir
    )
    
    # Setup profiling if enabled
    if args.profile:
        import cProfile
        import pstats
        import memory_profiler
        from memory_profiler import profile as memory_profile
        
        # Create profiling output directory
        profile_dir = Path(args.output_dir) / 'profiling'
        profile_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup cProfile
        profiler = cProfile.Profile()
        profiler.enable()
        
        main_logger.info("Profiling enabled - tracking CPU and memory usage")
        
        # Decorate the process_data method with memory profiling
        FeaturePipeline.process_data = memory_profile(FeaturePipeline.process_data)
    
    # Save profiling results if enabled
    if args.profile:
        profiler.disable()
        
        # Save CPU profiling results
        stats = pstats.Stats(profiler)
        stats.sort_stats('cumulative')
        
        # Save detailed profiling results
        stats.dump_stats(profile_dir / f'profile_{timestamp}.prof')
        
        # Save readable text summary
        with open(profile_dir / f'profile_summary_{timestamp}.txt', 'w') as f:
            stats.stream = f
            stats.print_stats()
            
        main_logger.info(f"Profiling results saved to {profile_dir}")
        
        # Log memory usage summary
        try:
            from memory_profiler import memory_usage
            mem_usage = memory_usage(-1, interval=1, timeout=1)
            peak_mem = max(mem_usage)
            main_logger.info(f"Peak memory usage: {peak_mem:.2f} MiB")
            
            # Save memory profile
            with open(profile_dir / f'memory_profile_{timestamp}.txt', 'w') as f:
                f.write(f"Peak memory usage: {peak_mem:.2f} MiB\n")
                f.write(f"Memory usage profile: {mem_usage}")
        except Exception as e:
            main_logger.warning(f"Error saving memory profile: {e}")
    
    if success:
        main_logger.info("Feature pipeline completed successfully.")
        print("Feature pipeline completed successfully.")
        return 0
    else:
        main_logger.error("Feature pipeline failed.")
        print("Feature pipeline failed.")
        return 1

if __name__ == "__main__":
    sys.exit(main())