"""
Hyperparameter Optimization using Optuna (Bayesian Optimization).
"""
import logging
import time
import traceback
from typing import Dict, Any, Tuple, Optional, Union, Protocol, Type

import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import make_scorer, f1_score, recall_score, precision_score, balanced_accuracy_score
from sklearn.base import clone, BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
# Remove LightGBM import
# import lightgbm as lgb
from optuna.distributions import (
    FloatDistribution,
    IntDistribution,
    CategoricalDistribution,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier

# Import MLflow for tracking
import mlflow

# Define a protocol for ModelConfig to properly type hint it
class ModelConfig(Protocol):
    """Protocol for model configuration objects."""
    name: str
    model_class: Type[BaseEstimator] 
    base_params: Dict[str, Any]
    hpo_params: Dict[str, Any]

# Use a specific logger for HPO
hpo_logger = logging.getLogger(__name__) # Use __name__ for module-specific logger

# Set up basic logging if not already configured
if not hpo_logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    hpo_logger.addHandler(handler)
    hpo_logger.setLevel(logging.INFO)


class OptunaOptimizer:
    """Handles hyperparameter optimization using Optuna."""

    def __init__(
        self,
        model_config: ModelConfig,
        X_train: pd.DataFrame,
        y_train: Union[pd.DataFrame, pd.Series, np.ndarray],
        n_trials: int = 50,
        timeout: int = 600,
        cv_folds: int = 5,
        random_state: int = 77,
        n_jobs: int = 1, # Optuna trials can run models in parallel, but CV inside might use n_jobs=-1
        binary_classification: bool = False
    ):
        """Initialize the OptunaOptimizer.
        
        Args:
            model_config: Configuration for the model to optimize
            X_train: Training features
            y_train: Training targets
            n_trials: Number of optimization trials
            timeout: Maximum time (seconds) for optimization
            cv_folds: Number of cross-validation folds
            random_state: Random seed for reproducibility
            n_jobs: Number of jobs to run in parallel
            binary_classification: Whether this is a binary classification problem
        """
        self.model_config = model_config
        self.X_train = X_train
        self.y_train = y_train
        self.n_trials = n_trials
        self.timeout = timeout
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.n_jobs_cv = n_jobs  # Number of jobs for CV
        
        self.model_class = model_config.model_class 
        self.base_params = model_config.base_params
        
        # Add direction attribute (for optimization direction)
        self.direction = 'maximize'  # We're maximizing scores
        
        # Add binary classification flag
        self.binary_classification = binary_classification
        
        # Check if model class has fit method
        if not hasattr(model_config.model_class, 'fit'):
            raise TypeError(f"Model class {model_config.model_class.__name__} must have a 'fit' method")
            
        # Check if X_train and y_train are valid
        if X_train.empty:
            raise ValueError("X_train cannot be empty")
        if isinstance(y_train, (pd.DataFrame, pd.Series)) and y_train.empty:
            raise ValueError("y_train cannot be empty")
            
        # Set up logger
        self.logger = logging.getLogger('hpo')
        self.logger.setLevel(logging.INFO)
        
        # Ensure basic handler is set up
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        
        # Track best values
        self.best_score_ = float('-inf')
        self.best_params_ = {}
        self.best_model_ = None

    def _ensure_1d_target(self, y: Union[pd.DataFrame, pd.Series, np.ndarray]) -> np.ndarray:
        """Convert targets to 1D numpy array."""
        if isinstance(y, pd.DataFrame):
            if y.shape[1] > 1:
                self.logger.debug(f"Converting multi-column target (shape {y.shape}) to 1D class indices.")
                return np.argmax(y.values, axis=1)
            else:
                return y.iloc[:, 0].values # Return the single column as array
        elif isinstance(y, pd.Series):
            return y.values
        elif isinstance(y, np.ndarray) and y.ndim > 1 and y.shape[1] > 1:
             self.logger.debug(f"Converting multi-column target ndarray (shape {y.shape}) to 1D class indices.")
             return np.argmax(y, axis=1)
        return y # Assume already 1D array

    def _ensure_compatible_logistic_params(self, params: Dict[str, Any]) -> None:
        """Ensure LogisticRegression parameters are compatible."""
        if not params or not isinstance(params, dict):
            self.logger.warning("Empty or invalid params passed to _ensure_compatible_logistic_params")
            return
            
        penalty = params.get('penalty')
        solver = params.get('solver')
        
        # First, handle l1_ratio - only keep it if penalty is elasticnet
        if penalty != 'elasticnet' and 'l1_ratio' in params:
            del params['l1_ratio']
            self.logger.debug(f"Removed l1_ratio parameter since penalty is {penalty}, not elasticnet")
        
        # The rest of the method remains the same
        compatible_solvers = {
            'l1': ['liblinear', 'saga'],
            'l2': ['lbfgs', 'newton-cg', 'liblinear', 'sag', 'saga'],
            'elasticnet': ['saga'],
            None: ['lbfgs', 'newton-cg', 'sag', 'saga'], # For penalty=None
        }

        # Skip if solver or penalty missing
        if solver is None:
            self.logger.debug("Solver not specified in params, skipping compatibility check")
            return
            
        # Handle penalty=None case correctly
        current_penalty_key = penalty if penalty is not None else None

        # Check compatibility and adjust
        if current_penalty_key in compatible_solvers and solver not in compatible_solvers[current_penalty_key]:
            original_solver = solver
            params['solver'] = compatible_solvers[current_penalty_key][0] # Pick the first compatible solver
            self.logger.debug(f"Switched solver from {original_solver} to {params['solver']} for penalty '{penalty}'.")

        # Handle l1_ratio - add a default if needed
        if penalty == 'elasticnet' and 'l1_ratio' not in params:
            params['l1_ratio'] = 0.5 # Default value
            self.logger.debug("Added default l1_ratio=0.5 for elasticnet penalty")

        # Fix incompatible combinations
        if solver == 'liblinear' and penalty == 'elasticnet':
            params['penalty'] = 'l1' # liblinear supports l1 or l2
            # Remove l1_ratio since we're no longer using elasticnet
            if 'l1_ratio' in params:
                del params['l1_ratio']
            self.logger.debug("Switched penalty to 'l1' for solver 'liblinear' and removed l1_ratio.")
        if solver in ['lbfgs', 'newton-cg', 'sag'] and penalty not in ['l2', None]:
            params['penalty'] = 'l2'
            # Remove l1_ratio since we're no longer using elasticnet
            if 'l1_ratio' in params:
                del params['l1_ratio']
            self.logger.debug(f"Switched penalty to 'l2' for solver '{solver}' and removed l1_ratio.")

        # Ensure penalty=None is properly set (not string 'none')
        if penalty is None:
            params['penalty'] = None

    def _objective(self, trial: optuna.trial.Trial) -> float:
        """Objective function for optimization.
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Performance metric to be maximized or minimized
        """
        # Get hyperparameters to optimize
        params = self.base_params.copy()
        
        try:
            # Sample hyperparameters from search space using trial
            for param_name, param_dist in self.model_config.hpo_params.items():
                # Skip certain parameters based on model type or conditionals
                if param_name == 'num_class' and self.binary_classification:
                    continue
                    
                # Special handling for logistic regression:
                # Only add l1_ratio if penalty is elasticnet
                if param_name == 'l1_ratio':
                    # Only sample l1_ratio if penalty is elasticnet
                    if 'penalty' in params and params['penalty'] == 'elasticnet':
                        if isinstance(param_dist, FloatDistribution):
                            params[param_name] = trial.suggest_float(
                                param_name, 
                                param_dist.low, 
                                param_dist.high,
                                step=getattr(param_dist, 'step', None),
                                log=getattr(param_dist, 'log', False)
                            )
                        else:
                            # Fallback for other distribution types
                            params[param_name] = trial.suggest_float(param_name, 0.0, 1.0)
                    # Otherwise, skip this parameter
                    continue

                # Special handling for XGBoost
                if self.model_config.name == 'xgboost':
                    # Handle objective parameter for binary classification
                    if param_name == 'objective' and self.binary_classification:
                        params['objective'] = 'binary:logistic'
                        continue
                    
                    # Skip num_class parameter for binary classification
                    if param_name == 'num_class' and self.binary_classification:
                        continue
                    
                    # For multiclass, ensure num_class is set correctly if objective is multi:softproba
                    if param_name == 'objective' and not self.binary_classification:
                        objective = trial.suggest_categorical(param_name, param_dist.choices)
                        params[param_name] = objective
                        if objective == 'multi:softproba':
                            # Ensure num_class is at least 3 for multiclass
                            params['num_class'] = 3
                        continue
                        
                # Handle interactive params for solver in LogisticRegression
                if param_name == 'solver' and self.model_config.name == 'logistic_regression':
                    # Use the appropriate suggestion method
                    if isinstance(param_dist, CategoricalDistribution):
                        solver = trial.suggest_categorical(param_name, param_dist.choices)
                    else:
                        # Fallback if not categorical
                        solver = trial.suggest_categorical(param_name, ['liblinear', 'saga', 'lbfgs'])
                        
                    penalty = params.get('penalty', None)
                    
                    # Adjust solver and penalty to be compatible
                    if solver == 'lbfgs' and penalty == 'l1':
                        # lbfgs doesn't support l1, change penalty to l2
                        params['penalty'] = 'l2'
                    elif solver == 'liblinear' and penalty == 'elasticnet':
                        # liblinear doesn't support elasticnet, change penalty to l1
                        params['penalty'] = 'l1'
                        # Remove l1_ratio if set since we're no longer using elasticnet
                        if 'l1_ratio' in params:
                            del params['l1_ratio']
                        
                    params[param_name] = solver
                    continue
                
                # Use the appropriate suggest method based on the distribution type
                if isinstance(param_dist, IntDistribution):
                    params[param_name] = trial.suggest_int(
                        param_name, 
                        param_dist.low, 
                        param_dist.high,
                        step=getattr(param_dist, 'step', 1),
                        log=getattr(param_dist, 'log', False)
                    )
                elif isinstance(param_dist, FloatDistribution):
                    params[param_name] = trial.suggest_float(
                        param_name, 
                        param_dist.low, 
                        param_dist.high,
                        step=getattr(param_dist, 'step', None),
                        log=getattr(param_dist, 'log', False)
                    )
                elif isinstance(param_dist, CategoricalDistribution):
                    params[param_name] = trial.suggest_categorical(
                        param_name,
                        param_dist.choices
                    )
                else:
                    # For any other parameter types, just use standard suggest
                    params[param_name] = trial.suggest_float(
                        param_name, 
                        0.0, 
                        1.0
                    )
                
            # Final validation for XGBoost parameters
            if self.model_config.name == 'xgboost':
                # Ensure binary classification has the right objective
                if self.binary_classification:
                    params['objective'] = 'binary:logistic'
                    if 'num_class' in params:
                        del params['num_class']  # Remove num_class for binary classification
                else:
                    # For multiclass, ensure num_class matches target classes
                    if params.get('objective') == 'multi:softproba':
                        # Count unique classes in the target
                        y_train = self._ensure_1d_target(self.y_train)
                        num_classes = len(np.unique(y_train))
                        params['num_class'] = num_classes
            
            # Ensure parameters are valid
            if self.model_config.name == 'logistic_regression':
                self._ensure_compatible_logistic_params(params)
                
            # Create model with these parameters
            model = self.model_class(**params)
            
            # Get target in the right format
            y_train = self._ensure_1d_target(self.y_train)
            
            # Use stratified K-fold CV for evaluation
            cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
            
            # Create scorer based on balanced_accuracy
            scoring = make_scorer(balanced_accuracy_score)
            
            # Run cross-validation
            cv_scores = cross_val_score(
                model, self.X_train, y_train, 
                cv=cv, scoring=scoring,
                n_jobs=self.n_jobs_cv # Allow parallel processing within CV 
            )
            
            # Get mean score
            score = cv_scores.mean()
            
            # Update best values if this is better
            if score > self.best_score_:
                self.best_score_ = score
                self.best_params_ = params.copy()
                
                # Train a model with the best parameters on all data
                best_model = self.model_class(**params)
                best_model.fit(self.X_train, y_train)
                self.best_model_ = best_model
            
            # Return mean CV score
            return score
            
        except Exception as e:
            self.logger.warning(f"Trial failed with error:\n{traceback.format_exc()}")
            # Return a very low score for failed trials
            return float('-inf')

    def optimize(self) -> Tuple[BaseEstimator, Dict[str, Any]]:
        """Run hyperparameter optimization.
        
        Returns:
            Tuple of (best_model, best_params)
        """
        self.logger.info(f"Optimizing model {self.model_config.name} with {self.n_trials} trials")
        
        try:
            # Create Optuna study
            study = optuna.create_study(
                direction="maximize",  # We're maximizing scores
                sampler=TPESampler(seed=self.random_state),
            )
            
            # Run optimization
            study.optimize(
                self._objective,
                n_trials=self.n_trials,
                timeout=self.timeout,
                n_jobs=1,  # Parallelize inside trials with CV instead
                show_progress_bar=True,
            )
            
            self.logger.info(f"Optimization completed after {len(study.trials)} trials")
            
            # Check if any valid trials completed
            if len(study.trials) == 0 or study.best_trial is None:
                raise RuntimeError("No valid trials completed")
                
            try:
                self.logger.info(f"Best score: {study.best_value:.4f}")
            except Exception as e:
                # If no trials completed successfully, this will fail
                self.logger.error(f"Error accessing best value: {e}")
            
            # If we have a best model from the trials, return it
            if hasattr(self, 'best_model_') and self.best_model_ is not None:
                # Use model already trained during trials
                best_model = self.best_model_
                self.logger.info("Using best model trained during optimization")
                
                # Return optimized model and parameters
                return best_model, self.best_params_
            
            # Otherwise, fallback to standard approach (retrain with best params)
            # Update best parameters
            best_params = {**self.base_params, **study.best_params}
            
            # Log model-specific information
            model_class = self.model_class
            
            # Handle model-specific parameter compatibility
            if model_class == LogisticRegression:
                self._ensure_compatible_logistic_params(best_params)
            
            # Train a model with the best parameters
            self.logger.info(f"Training model with best parameters: {best_params}")
            
            try:
                best_model = model_class(**best_params)
                best_model.fit(self.X_train, self.y_train)
                return best_model, best_params
                
            except Exception as e:
                self.logger.error(f"Error training model with best parameters: {e}")
                traceback.print_exc()
                # Create a fallback model with base parameters
                best_model = model_class(**self.base_params)
                best_model.fit(self.X_train, self.y_train)
                self.logger.info("Using fallback model with base parameters")
                return best_model, self.base_params
                
        except Exception as e:
            self.logger.error(f"Error during optimization: {e}")
            traceback.print_exc()
            
            # Create a fallback model with base parameters
            model_class = self.model_class
            best_model = model_class(**self.base_params)
            best_model.fit(self.X_train, self.y_train)
            
            self.logger.info("Using fallback model with base parameters due to optimization error")
            return best_model, self.base_params
