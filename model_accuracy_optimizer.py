"""
Advanced Model Accuracy Optimizer for MediWatch Pipeline 5.2.0

This module provides comprehensive model accuracy improvements including:
- Advanced feature engineering techniques
- Ensemble methods and model stacking
- AutoML integration
- Sophisticated validation strategies
- Feature selection optimization
- Model calibration and uncertainty estimation
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Tuple, Callable
from dataclasses import dataclass, field
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, GridSearchCV, 
    RandomizedSearchCV, validation_curve
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)
from sklearn.preprocessing import (
    StandardScaler, RobustScaler, MinMaxScaler, PowerTransformer,
    PolynomialFeatures, QuantileTransformer
)
from sklearn.feature_selection import (
    SelectKBest, f_classif, mutual_info_classif, chi2,
    RFE, RFECV, SelectFromModel, VarianceThreshold
)
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    VotingClassifier, BaggingClassifier, AdaBoostClassifier,
    StackingClassifier
)
from sklearn.linear_model import LogisticRegression, ElasticNet
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
import xgboost as xgb
import logging
import joblib
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import optuna
from optuna.distributions import FloatDistribution, IntDistribution, CategoricalDistribution

# AutoML frameworks (optional)
try:
    import autosklearn.classification
    AUTOSKLEARN_AVAILABLE = True
except ImportError:
    AUTOSKLEARN_AVAILABLE = False

try:
    from flaml import AutoML
    FLAML_AVAILABLE = True
except ImportError:
    FLAML_AVAILABLE = False

from utils import setup_logger


@dataclass
class ModelAccuracyConfig:
    """Configuration for model accuracy optimization."""
    enable_automl: bool = False
    automl_time_budget: int = 300  # seconds
    ensemble_size: int = 5
    cv_folds: int = 5
    validation_strategy: str = "stratified_kfold"  # Options: stratified_kfold, time_series, group_kfold
    feature_selection_methods: List[str] = field(default_factory=lambda: ["mutual_info", "rfe", "lasso"])
    scaling_methods: List[str] = field(default_factory=lambda: ["standard", "robust", "quantile"])
    polynomial_degree: int = 2
    enable_feature_interactions: bool = True
    enable_calibration: bool = True
    enable_uncertainty: bool = True
    optimize_threshold: bool = True


class AdvancedFeatureEngineer(BaseEstimator, TransformerMixin):
    """Advanced feature engineering transformer."""
    
    def __init__(self, 
                 polynomial_degree: int = 2,
                 enable_interactions: bool = True,
                 enable_log_transform: bool = True,
                 enable_binning: bool = True,
                 n_bins: int = 10):
        self.polynomial_degree = polynomial_degree
        self.enable_interactions = enable_interactions
        self.enable_log_transform = enable_log_transform
        self.enable_binning = enable_binning
        self.n_bins = n_bins
        
        self.poly_features = None
        self.feature_names = []
        self.numeric_features = []
        self.categorical_features = []
        
    def fit(self, X: pd.DataFrame, y=None):
        """Fit the feature engineer."""
        self.feature_names = list(X.columns)
        self.numeric_features = list(X.select_dtypes(include=[np.number]).columns)
        self.categorical_features = list(X.select_dtypes(exclude=[np.number]).columns)
        
        if self.enable_interactions and len(self.numeric_features) > 1:
            # Fit polynomial features for interactions
            self.poly_features = PolynomialFeatures(
                degree=self.polynomial_degree,
                interaction_only=True,
                include_bias=False
            )
            self.poly_features.fit(X[self.numeric_features])
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform features with advanced engineering."""
        X_transformed = X.copy()
        
        # 1. Log transformations for skewed features
        if self.enable_log_transform:
            for col in self.numeric_features:
                if X_transformed[col].min() > 0:  # Only positive values
                    skewness = stats.skew(X_transformed[col])
                    if abs(skewness) > 1:  # Highly skewed
                        X_transformed[f'{col}_log'] = np.log1p(X_transformed[col])
        
        # 2. Polynomial features and interactions
        if self.enable_interactions and self.poly_features is not None:
            poly_array = self.poly_features.transform(X_transformed[self.numeric_features])
            poly_feature_names = self.poly_features.get_feature_names_out(self.numeric_features)
            
            # Add only interaction terms (not original features)
            interaction_mask = [
                len(name.split(' ')) > 1 for name in poly_feature_names
            ]
            interaction_features = poly_array[:, interaction_mask]
            interaction_names = [
                name for name, mask in zip(poly_feature_names, interaction_mask) if mask
            ]
            
            # Add to dataframe
            for i, name in enumerate(interaction_names):
                X_transformed[f'interaction_{name}'] = interaction_features[:, i]
        
        # 3. Binning for numerical features
        if self.enable_binning:
            for col in self.numeric_features:
                try:
                    X_transformed[f'{col}_binned'] = pd.cut(
                        X_transformed[col], 
                        bins=self.n_bins, 
                        labels=False
                    )
                except:
                    pass  # Skip if binning fails
        
        # 4. Statistical features
        if len(self.numeric_features) > 2:
            # Mean, std across features for each row
            numeric_data = X_transformed[self.numeric_features]
            X_transformed['feature_mean'] = numeric_data.mean(axis=1)
            X_transformed['feature_std'] = numeric_data.std(axis=1)
            X_transformed['feature_sum'] = numeric_data.sum(axis=1)
            X_transformed['feature_max'] = numeric_data.max(axis=1)
            X_transformed['feature_min'] = numeric_data.min(axis=1)
            X_transformed['feature_range'] = X_transformed['feature_max'] - X_transformed['feature_min']
        
        return X_transformed


class EnsembleOptimizer:
    """Advanced ensemble methods optimizer."""
    
    def __init__(self, config: ModelAccuracyConfig):
        self.config = config
        self.logger = setup_logger(__name__, "output/logs", "ensemble_optimizer")
        self.base_models = []
        self.ensemble_models = {}
        
    def create_base_models(self, random_state: int = 42) -> List[BaseEstimator]:
        """Create diverse base models for ensemble."""
        base_models = [
            # Tree-based models
            RandomForestClassifier(n_estimators=100, random_state=random_state),
            ExtraTreesClassifier(n_estimators=100, random_state=random_state),
            GradientBoostingClassifier(random_state=random_state),
            xgb.XGBClassifier(random_state=random_state, eval_metric='logloss'),
            
            # Linear models
            LogisticRegression(random_state=random_state, max_iter=1000),
            
            # Instance-based
            KNeighborsClassifier(n_neighbors=5),
            
            # Naive Bayes
            GaussianNB(),
            
            # SVM (for smaller datasets)
            SVC(probability=True, random_state=random_state),
        ]
        
        self.base_models = base_models
        return base_models
    
    def create_voting_ensemble(self, base_models: List[BaseEstimator], voting: str = 'soft') -> VotingClassifier:
        """Create voting ensemble."""
        estimators = [(f'model_{i}', model) for i, model in enumerate(base_models)]
        voting_ensemble = VotingClassifier(estimators=estimators, voting=voting)
        self.ensemble_models['voting'] = voting_ensemble
        return voting_ensemble
    
    def create_stacking_ensemble(self, base_models: List[BaseEstimator], 
                               meta_learner=None) -> StackingClassifier:
        """Create stacking ensemble."""
        if meta_learner is None:
            meta_learner = LogisticRegression()
        
        estimators = [(f'model_{i}', model) for i, model in enumerate(base_models)]
        stacking_ensemble = StackingClassifier(
            estimators=estimators,
            final_estimator=meta_learner,
            cv=self.config.cv_folds
        )
        self.ensemble_models['stacking'] = stacking_ensemble
        return stacking_ensemble
    
    def create_bagging_ensemble(self, base_estimator=None) -> BaggingClassifier:
        """Create bagging ensemble."""
        if base_estimator is None:
            base_estimator = DecisionTreeClassifier()
        
        bagging_ensemble = BaggingClassifier(
            base_estimator=base_estimator,
            n_estimators=self.config.ensemble_size,
            random_state=42
        )
        self.ensemble_models['bagging'] = bagging_ensemble
        return bagging_ensemble
    
    def optimize_ensemble_weights(self, models: List[BaseEstimator], 
                                X_val: np.ndarray, y_val: np.ndarray) -> List[float]:
        """Optimize ensemble weights using validation data."""
        from scipy.optimize import minimize
        
        # Get predictions from all models
        predictions = np.array([model.predict_proba(X_val)[:, 1] for model in models]).T
        
        def objective(weights):
            weights = weights / np.sum(weights)  # Normalize
            ensemble_pred = np.average(predictions, weights=weights, axis=1)
            return -roc_auc_score(y_val, ensemble_pred)
        
        # Optimize weights
        n_models = len(models)
        initial_weights = np.ones(n_models) / n_models
        bounds = [(0, 1) for _ in range(n_models)]
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        
        result = minimize(objective, initial_weights, bounds=bounds, constraints=constraints)
        
        return result.x if result.success else initial_weights


class FeatureSelectionOptimizer:
    """Advanced feature selection optimizer."""
    
    def __init__(self, config: ModelAccuracyConfig):
        self.config = config
        self.logger = setup_logger(__name__, "output/logs", "feature_selection")
        self.selectors = {}
        self.feature_scores = {}
    
    def mutual_info_selection(self, X: pd.DataFrame, y: pd.Series, k: int = 'all') -> List[str]:
        """Select features using mutual information."""
        selector = SelectKBest(score_func=mutual_info_classif, k=k)
        selector.fit(X, y)
        
        # Get feature scores
        scores = selector.scores_
        feature_scores = dict(zip(X.columns, scores))
        self.feature_scores['mutual_info'] = feature_scores
        
        selected_features = X.columns[selector.get_support()].tolist()
        self.selectors['mutual_info'] = selector
        
        self.logger.info(f"Mutual info selected {len(selected_features)} features")
        return selected_features
    
    def rfe_selection(self, X: pd.DataFrame, y: pd.Series, 
                     estimator=None, n_features: int = 10) -> List[str]:
        """Select features using Recursive Feature Elimination."""
        if estimator is None:
            estimator = RandomForestClassifier(n_estimators=50, random_state=42)
        
        selector = RFECV(estimator, cv=self.config.cv_folds, scoring='roc_auc')
        selector.fit(X, y)
        
        selected_features = X.columns[selector.get_support()].tolist()
        self.selectors['rfe'] = selector
        
        # Get feature rankings
        rankings = dict(zip(X.columns, selector.ranking_))
        self.feature_scores['rfe'] = rankings
        
        self.logger.info(f"RFE selected {len(selected_features)} features")
        return selected_features
    
    def lasso_selection(self, X: pd.DataFrame, y: pd.Series, alpha: float = 0.01) -> List[str]:
        """Select features using L1 regularization (Lasso)."""
        from sklearn.linear_model import LassoCV
        
        # Use LassoCV to find optimal alpha
        lasso = LassoCV(cv=self.config.cv_folds, random_state=42)
        lasso.fit(X, y)
        
        # Select features with non-zero coefficients
        selected_mask = np.abs(lasso.coef_) > 1e-6
        selected_features = X.columns[selected_mask].tolist()
        
        # Get feature coefficients
        coefficients = dict(zip(X.columns, lasso.coef_))
        self.feature_scores['lasso'] = coefficients
        self.selectors['lasso'] = lasso
        
        self.logger.info(f"Lasso selected {len(selected_features)} features")
        return selected_features
    
    def variance_threshold_selection(self, X: pd.DataFrame, threshold: float = 0.01) -> List[str]:
        """Remove features with low variance."""
        selector = VarianceThreshold(threshold=threshold)
        selector.fit(X)
        
        selected_features = X.columns[selector.get_support()].tolist()
        self.selectors['variance'] = selector
        
        self.logger.info(f"Variance threshold removed {len(X.columns) - len(selected_features)} features")
        return selected_features
    
    def correlation_selection(self, X: pd.DataFrame, threshold: float = 0.95) -> List[str]:
        """Remove highly correlated features."""
        corr_matrix = X.corr().abs()
        upper_triangle = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Find features to drop
        to_drop = [column for column in upper_triangle.columns 
                  if any(upper_triangle[column] > threshold)]
        
        selected_features = [col for col in X.columns if col not in to_drop]
        
        self.logger.info(f"Correlation analysis removed {len(to_drop)} features")
        return selected_features
    
    def ensemble_feature_selection(self, X: pd.DataFrame, y: pd.Series, 
                                 top_k: int = None) -> List[str]:
        """Combine multiple feature selection methods."""
        all_selected = {}
        
        # Apply different selection methods
        if 'mutual_info' in self.config.feature_selection_methods:
            mi_features = self.mutual_info_selection(X, y)
            for feature in mi_features:
                all_selected[feature] = all_selected.get(feature, 0) + 1
        
        if 'rfe' in self.config.feature_selection_methods:
            rfe_features = self.rfe_selection(X, y)
            for feature in rfe_features:
                all_selected[feature] = all_selected.get(feature, 0) + 1
        
        if 'lasso' in self.config.feature_selection_methods:
            lasso_features = self.lasso_selection(X, y)
            for feature in lasso_features:
                all_selected[feature] = all_selected.get(feature, 0) + 1
        
        # Rank features by how many methods selected them
        ranked_features = sorted(all_selected.items(), key=lambda x: x[1], reverse=True)
        
        if top_k is None:
            top_k = len(ranked_features) // 2  # Select top half
        
        final_features = [feature for feature, count in ranked_features[:top_k]]
        
        self.logger.info(f"Ensemble selection chose {len(final_features)} features")
        return final_features


class ModelCalibrator:
    """Model calibration and uncertainty estimation."""
    
    def __init__(self, config: ModelAccuracyConfig):
        self.config = config
        self.logger = setup_logger(__name__, "output/logs", "model_calibrator")
        self.calibrated_models = {}
    
    def calibrate_model(self, model: BaseEstimator, X_cal: np.ndarray, 
                       y_cal: np.ndarray, method: str = 'isotonic') -> CalibratedClassifierCV:
        """Calibrate model probabilities."""
        calibrated_model = CalibratedClassifierCV(
            model, method=method, cv=self.config.cv_folds
        )
        calibrated_model.fit(X_cal, y_cal)
        
        self.calibrated_models[f"{model.__class__.__name__}_{method}"] = calibrated_model
        self.logger.info(f"Calibrated {model.__class__.__name__} using {method}")
        
        return calibrated_model
    
    def estimate_uncertainty(self, model: BaseEstimator, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate prediction uncertainty using multiple methods."""
        if hasattr(model, 'predict_proba'):
            # Use probability confidence as uncertainty measure
            probas = model.predict_proba(X)
            max_probas = np.max(probas, axis=1)
            uncertainty = 1 - max_probas  # Higher uncertainty for lower confidence
            
            predictions = model.predict(X)
            return predictions, uncertainty
        else:
            predictions = model.predict(X)
            # Uniform uncertainty if no probability estimates
            uncertainty = np.ones(len(predictions)) * 0.5
            return predictions, uncertainty


class AutoMLOptimizer:
    """AutoML integration for automated model optimization."""
    
    def __init__(self, config: ModelAccuracyConfig):
        self.config = config
        self.logger = setup_logger(__name__, "output/logs", "automl_optimizer")
        self.automl_models = {}
    
    def optimize_with_autosklearn(self, X_train: np.ndarray, y_train: np.ndarray,
                                X_test: np.ndarray, y_test: np.ndarray) -> Optional[Any]:
        """Optimize using auto-sklearn."""
        if not AUTOSKLEARN_AVAILABLE:
            self.logger.warning("auto-sklearn not available")
            return None
        
        automl = autosklearn.classification.AutoSklearnClassifier(
            time_left_for_this_task=self.config.automl_time_budget,
            per_run_time_limit=30,
            tmp_folder='/tmp/autosklearn_tmp',
            output_folder='/tmp/autosklearn_out',
        )
        
        automl.fit(X_train, y_train)
        predictions = automl.predict(X_test)
        
        self.automl_models['autosklearn'] = automl
        self.logger.info("auto-sklearn optimization completed")
        
        return automl
    
    def optimize_with_flaml(self, X_train: np.ndarray, y_train: np.ndarray,
                          X_test: np.ndarray, y_test: np.ndarray) -> Optional[Any]:
        """Optimize using FLAML."""
        if not FLAML_AVAILABLE:
            self.logger.warning("FLAML not available")
            return None
        
        automl = AutoML()
        automl.fit(
            X_train, y_train,
            task="classification",
            time_budget=self.config.automl_time_budget,
            metric="roc_auc"
        )
        
        predictions = automl.predict(X_test)
        
        self.automl_models['flaml'] = automl
        self.logger.info("FLAML optimization completed")
        
        return automl


class ModelAccuracyOptimizer:
    """Main class orchestrating all model accuracy improvements."""
    
    def __init__(self, config: Optional[ModelAccuracyConfig] = None):
        self.config = config or ModelAccuracyConfig()
        self.logger = setup_logger(__name__, "output/logs", "model_accuracy_optimizer")
        
        # Initialize components
        self.feature_engineer = AdvancedFeatureEngineer(
            polynomial_degree=self.config.polynomial_degree,
            enable_interactions=self.config.enable_feature_interactions
        )
        self.ensemble_optimizer = EnsembleOptimizer(self.config)
        self.feature_selector = FeatureSelectionOptimizer(self.config)
        self.calibrator = ModelCalibrator(self.config)
        self.automl_optimizer = AutoMLOptimizer(self.config)
        
        # Results storage
        self.optimization_results = {}
        
        self.logger.info("Model Accuracy Optimizer initialized")
    
    def optimize_features(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Apply comprehensive feature optimization."""
        self.logger.info("Starting feature optimization...")
        
        # 1. Advanced feature engineering
        X_engineered = self.feature_engineer.fit_transform(X)
        self.logger.info(f"Feature engineering: {X.shape[1]} -> {X_engineered.shape[1]} features")
        
        # 2. Feature selection
        selected_features = self.feature_selector.ensemble_feature_selection(
            X_engineered, y, top_k=min(50, X_engineered.shape[1] // 2)
        )
        X_selected = X_engineered[selected_features]
        
        self.logger.info(f"Feature selection: {X_engineered.shape[1]} -> {X_selected.shape[1]} features")
        
        return X_selected
    
    def optimize_single_model(self, model: BaseEstimator, X_train: np.ndarray, 
                            y_train: np.ndarray, X_val: np.ndarray, 
                            y_val: np.ndarray) -> Dict[str, Any]:
        """Optimize a single model with hyperparameter tuning."""
        # Create Optuna study for this model
        study = optuna.create_study(direction='maximize')
        
        def objective(trial):
            # Define hyperparameter space based on model type
            if isinstance(model, RandomForestClassifier):
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                    'max_depth': trial.suggest_int('max_depth', 3, 20),
                    'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                    'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                }
            elif isinstance(model, xgb.XGBClassifier):
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                }
            else:
                params = {}  # Use default parameters
            
            # Create model with suggested parameters
            model_copy = model.__class__(**{**model.get_params(), **params})
            
            # Cross-validation score
            scores = cross_val_score(model_copy, X_train, y_train, 
                                   cv=self.config.cv_folds, scoring='roc_auc')
            return scores.mean()
        
        # Optimize
        study.optimize(objective, n_trials=50, timeout=300)
        
        # Train best model
        best_params = study.best_params
        optimized_model = model.__class__(**{**model.get_params(), **best_params})
        optimized_model.fit(X_train, y_train)
        
        # Evaluate
        val_score = roc_auc_score(y_val, optimized_model.predict_proba(X_val)[:, 1])
        
        return {
            'model': optimized_model,
            'best_params': best_params,
            'validation_score': val_score,
            'optimization_study': study
        }
    
    def create_optimized_ensemble(self, X_train: np.ndarray, y_train: np.ndarray,
                                X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """Create and optimize ensemble models."""
        self.logger.info("Creating optimized ensemble...")
        
        # Create base models
        base_models = self.ensemble_optimizer.create_base_models()
        
        # Optimize each base model
        optimized_models = []
        for model in base_models:
            try:
                result = self.optimize_single_model(model, X_train, y_train, X_val, y_val)
                optimized_models.append(result['model'])
            except Exception as e:
                self.logger.warning(f"Failed to optimize {model.__class__.__name__}: {e}")
                # Use default model
                model.fit(X_train, y_train)
                optimized_models.append(model)
        
        # Create ensemble
        voting_ensemble = self.ensemble_optimizer.create_voting_ensemble(optimized_models)
        voting_ensemble.fit(X_train, y_train)
        
        stacking_ensemble = self.ensemble_optimizer.create_stacking_ensemble(optimized_models)
        stacking_ensemble.fit(X_train, y_train)
        
        # Evaluate ensembles
        voting_score = roc_auc_score(y_val, voting_ensemble.predict_proba(X_val)[:, 1])
        stacking_score = roc_auc_score(y_val, stacking_ensemble.predict_proba(X_val)[:, 1])
        
        self.logger.info(f"Voting ensemble score: {voting_score:.4f}")
        self.logger.info(f"Stacking ensemble score: {stacking_score:.4f}")
        
        # Choose best ensemble
        best_ensemble = voting_ensemble if voting_score > stacking_score else stacking_ensemble
        best_score = max(voting_score, stacking_score)
        
        return {
            'ensemble': best_ensemble,
            'score': best_score,
            'voting_ensemble': voting_ensemble,
            'stacking_ensemble': stacking_ensemble,
            'base_models': optimized_models
        }
    
    def optimize_complete_pipeline(self, X_train: pd.DataFrame, y_train: pd.Series,
                                 X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Run complete model accuracy optimization pipeline."""
        self.logger.info("Starting complete model accuracy optimization...")
        
        # Split training data for validation
        from sklearn.model_selection import train_test_split
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        # 1. Feature optimization
        X_tr_optimized = self.optimize_features(X_tr, y_tr)
        X_val_optimized = self.feature_engineer.transform(X_val)[X_tr_optimized.columns]
        X_test_optimized = self.feature_engineer.transform(X_test)[X_tr_optimized.columns]
        
        # 2. Create optimized ensemble
        ensemble_result = self.create_optimized_ensemble(
            X_tr_optimized.values, y_tr.values,
            X_val_optimized.values, y_val.values
        )
        
        # 3. Model calibration
        if self.config.enable_calibration:
            calibrated_ensemble = self.calibrator.calibrate_model(
                ensemble_result['ensemble'], 
                X_val_optimized.values, 
                y_val.values
            )
        else:
            calibrated_ensemble = ensemble_result['ensemble']
        
        # 4. Final evaluation
        test_predictions = calibrated_ensemble.predict_proba(X_test_optimized.values)[:, 1]
        test_score = roc_auc_score(y_test, test_predictions)
        
        # 5. Uncertainty estimation
        if self.config.enable_uncertainty:
            predictions, uncertainty = self.calibrator.estimate_uncertainty(
                calibrated_ensemble, X_test_optimized.values
            )
        else:
            predictions = calibrated_ensemble.predict(X_test_optimized.values)
            uncertainty = None
        
        # Store results
        results = {
            'final_model': calibrated_ensemble,
            'test_score': test_score,
            'predictions': predictions,
            'prediction_probabilities': test_predictions,
            'uncertainty': uncertainty,
            'feature_names': list(X_tr_optimized.columns),
            'ensemble_details': ensemble_result,
            'feature_scores': self.feature_selector.feature_scores
        }
        
        self.optimization_results = results
        self.logger.info(f"Optimization complete. Final test score: {test_score:.4f}")
        
        return results
    
    def save_results(self, output_dir: str) -> None:
        """Save optimization results."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        if 'final_model' in self.optimization_results:
            joblib.dump(
                self.optimization_results['final_model'],
                output_dir / 'optimized_model.joblib'
            )
        
        # Save feature engineer
        joblib.dump(
            self.feature_engineer,
            output_dir / 'feature_engineer.joblib'
        )
        
        # Save results metadata
        metadata = {
            k: v for k, v in self.optimization_results.items()
            if k not in ['final_model', 'ensemble_details']
        }
        
        # Convert numpy arrays to lists for JSON serialization
        for key, value in metadata.items():
            if isinstance(value, np.ndarray):
                metadata[key] = value.tolist()
        
        with open(output_dir / 'optimization_results.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.logger.info(f"Results saved to {output_dir}")


# Example usage
if __name__ == "__main__":
    # Create sample data
    from sklearn.datasets import make_classification
    
    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=10,
        n_redundant=5, n_clusters_per_class=1, random_state=42
    )
    
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    y_series = pd.Series(y)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_series, test_size=0.2, random_state=42, stratify=y_series
    )
    
    # Optimize
    config = ModelAccuracyConfig(
        enable_automl=False,  # Disabled for this example
        ensemble_size=3,
        enable_calibration=True,
        enable_uncertainty=True
    )
    
    optimizer = ModelAccuracyOptimizer(config)
    results = optimizer.optimize_complete_pipeline(X_train, y_train, X_test, y_test)
    
    print(f"Final test score: {results['test_score']:.4f}")
    
    # Save results
    optimizer.save_results("output/model_optimization")