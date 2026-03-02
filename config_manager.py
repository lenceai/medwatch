"""
Advanced Configuration Manager with Environment Support
Provides dynamic configuration loading, validation, and hot-reloading.
"""

import os
import yaml
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Union, List, Type, TypeVar, Generic
from dataclasses import dataclass, field, fields
from datetime import datetime
import threading
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from pydantic import BaseModel, ValidationError, validator

from utils import setup_logger


T = TypeVar('T', bound=BaseModel)


class ConfigFileHandler(FileSystemEventHandler):
    """File system handler for config file changes."""
    
    def __init__(self, config_manager: 'ConfigManager'):
        self.config_manager = config_manager
        self.logger = logging.getLogger('config_watcher')
        
    def on_modified(self, event):
        """Handle config file modifications."""
        if event.is_directory:
            return
            
        config_path = Path(event.src_path)
        if config_path.suffix in ['.yaml', '.yml', '.json'] and config_path.name in self.config_manager.watched_files:
            self.logger.info(f"Config file changed: {config_path}")
            self.config_manager.reload_config()


@dataclass
class EnvironmentConfig:
    """Configuration for different environments."""
    name: str
    debug: bool = False
    log_level: str = "INFO"
    database_url: Optional[str] = None
    api_endpoints: Dict[str, str] = field(default_factory=dict)
    feature_flags: Dict[str, bool] = field(default_factory=dict)
    performance_settings: Dict[str, Any] = field(default_factory=dict)


class PipelineConfig(BaseModel):
    """Pydantic model for pipeline configuration with validation."""
    
    # Data processing
    batch_size: int = 1000
    n_jobs: int = -1
    memory_limit_gb: int = 8
    
    # Feature engineering
    n_features: int = 7
    feature_selection_method: str = "mutual_info"
    enable_feature_caching: bool = True
    
    # Model training
    n_trials: int = 50
    timeout_seconds: int = 600
    cv_folds: int = 5
    random_state: int = 77
    
    # Performance optimization
    enable_numba: bool = True
    enable_parallel_processing: bool = True
    use_gpu: bool = False
    
    # MLOps
    mlflow_tracking_uri: Optional[str] = None
    experiment_name: str = "mediwatch_experiment"
    enable_model_registry: bool = True
    
    @validator('batch_size')
    def validate_batch_size(cls, v):
        if v <= 0:
            raise ValueError('batch_size must be positive')
        return v
        
    @validator('n_features')
    def validate_n_features(cls, v):
        if v <= 0 or v > 100:
            raise ValueError('n_features must be between 1 and 100')
        return v
        
    @validator('feature_selection_method')
    def validate_feature_selection(cls, v):
        valid_methods = ['mutual_info', 'f_classif', 'chi2', 'variance_threshold']
        if v not in valid_methods:
            raise ValueError(f'feature_selection_method must be one of {valid_methods}')
        return v


class ModelConfig(BaseModel):
    """Configuration for model training."""
    
    # Model selection
    algorithms: List[str] = [
        'logistic_regression', 'random_forest', 'gradient_boosting', 
        'xgboost', 'extra_trees'
    ]
    
    # Class imbalance handling
    use_smote: bool = False
    smote_strategy: str = "auto"
    class_weight: str = "balanced"
    
    # Optimization
    optimization_metric: str = "f1_weighted"
    early_stopping_rounds: int = 10
    
    # Model persistence
    save_intermediate_models: bool = True
    model_compression: bool = True
    
    @validator('algorithms')
    def validate_algorithms(cls, v):
        valid_algos = [
            'logistic_regression', 'knn', 'random_forest', 'gradient_boosting',
            'decision_tree', 'extra_trees', 'xgboost', 'adaboost'
        ]
        for algo in v:
            if algo not in valid_algos:
                raise ValueError(f'Unknown algorithm: {algo}. Valid options: {valid_algos}')
        return v


class InferenceConfig(BaseModel):
    """Configuration for inference pipeline."""
    
    # Threshold optimization
    optimize_threshold: bool = True
    threshold_metric: str = "f1"
    threshold_search_range: tuple = (0.1, 0.9)
    threshold_search_steps: int = 50
    
    # Batch processing
    inference_batch_size: int = 5000
    enable_streaming: bool = False
    
    # Model selection
    ensemble_method: str = "voting"  # voting, stacking, blending
    model_weight_strategy: str = "performance"  # equal, performance, dynamic
    
    # Output configuration
    save_probabilities: bool = True
    save_feature_importance: bool = True
    generate_explanations: bool = False


class ConfigManager(Generic[T]):
    """Advanced configuration manager with hot-reloading and validation."""
    
    def __init__(
        self, 
        config_dir: Union[str, Path] = "configs",
        environment: str = "development",
        enable_hot_reload: bool = True,
        config_schema: Optional[Type[T]] = None
    ):
        """Initialize the configuration manager.
        
        Args:
            config_dir: Directory containing configuration files
            environment: Current environment (development, production, testing)
            enable_hot_reload: Whether to enable hot-reloading of config files
            config_schema: Pydantic model class for config validation
        """
        self.config_dir = Path(config_dir)
        self.environment = environment
        self.enable_hot_reload = enable_hot_reload
        self.config_schema = config_schema
        self.logger = setup_logger(__name__, None, "config_manager")
        
        # Ensure config directory exists
        self.config_dir.mkdir(parents=True, exist_ok=True)
        
        # Configuration storage
        self.configs: Dict[str, Any] = {}
        self.cached_configs: Dict[str, Any] = {}
        self.last_reload_time = time.time()
        self.config_lock = threading.RLock()
        
        # File watching
        self.watched_files: List[str] = []
        self.observer: Optional[Observer] = None
        
        # Load initial configuration
        self._load_all_configs()
        
        # Set up file watching if enabled
        if self.enable_hot_reload:
            self._setup_file_watcher()
            
    def _load_all_configs(self) -> None:
        """Load all configuration files from the config directory."""
        with self.config_lock:
            config_files = list(self.config_dir.glob("*.yaml")) + list(self.config_dir.glob("*.yml")) + list(self.config_dir.glob("*.json"))
            
            for config_file in config_files:
                try:
                    config_name = config_file.stem
                    config_data = self._load_config_file(config_file)
                    
                    # Apply environment-specific overrides
                    if self.environment in config_data:
                        env_config = config_data[self.environment]
                        if isinstance(config_data.get('default'), dict) and isinstance(env_config, dict):
                            # Merge default with environment-specific settings
                            merged_config = {**config_data['default'], **env_config}
                            config_data = merged_config
                        else:
                            config_data = env_config
                    elif 'default' in config_data:
                        config_data = config_data['default']
                        
                    # Validate configuration if schema is provided
                    if self.config_schema:
                        try:
                            validated_config = self.config_schema(**config_data)
                            config_data = validated_config.dict()
                        except ValidationError as e:
                            self.logger.error(f"Configuration validation failed for {config_name}: {e}")
                            continue
                            
                    self.configs[config_name] = config_data
                    self.watched_files.append(config_file.name)
                    self.logger.info(f"Loaded configuration: {config_name}")
                    
                except Exception as e:
                    self.logger.error(f"Failed to load config file {config_file}: {e}")
                    
    def _load_config_file(self, config_path: Path) -> Dict[str, Any]:
        """Load a single configuration file."""
        with open(config_path, 'r') as file:
            if config_path.suffix.lower() == '.json':
                return json.load(file)
            else:
                return yaml.safe_load(file) or {}
                
    def _setup_file_watcher(self) -> None:
        """Set up file system watcher for hot-reloading."""
        try:
            event_handler = ConfigFileHandler(self)
            self.observer = Observer()
            self.observer.schedule(event_handler, str(self.config_dir), recursive=False)
            self.observer.start()
            self.logger.info("File watcher started for hot-reloading")
        except Exception as e:
            self.logger.warning(f"Failed to set up file watcher: {e}")
            
    def get_config(self, config_name: str, default: Any = None) -> Any:
        """Get configuration by name."""
        with self.config_lock:
            return self.configs.get(config_name, default)
            
    def get_nested_config(self, config_path: str, default: Any = None) -> Any:
        """Get nested configuration using dot notation (e.g., 'database.host')."""
        with self.config_lock:
            keys = config_path.split('.')
            config = self.configs
            
            try:
                for key in keys:
                    config = config[key]
                return config
            except (KeyError, TypeError):
                return default
                
    def set_config(self, config_name: str, value: Any) -> None:
        """Set configuration value at runtime."""
        with self.config_lock:
            self.configs[config_name] = value
            self.logger.info(f"Updated configuration: {config_name}")
            
    def update_config(self, config_name: str, updates: Dict[str, Any]) -> None:
        """Update configuration with partial updates."""
        with self.config_lock:
            if config_name in self.configs and isinstance(self.configs[config_name], dict):
                self.configs[config_name].update(updates)
                self.logger.info(f"Updated configuration {config_name} with {len(updates)} changes")
            else:
                self.configs[config_name] = updates
                
    def reload_config(self) -> None:
        """Manually reload all configurations."""
        with self.config_lock:
            old_configs = self.configs.copy()
            self.configs.clear()
            self._load_all_configs()
            self.last_reload_time = time.time()
            
            # Log changes
            for config_name, config_value in self.configs.items():
                if config_name not in old_configs:
                    self.logger.info(f"New configuration added: {config_name}")
                elif old_configs[config_name] != config_value:
                    self.logger.info(f"Configuration changed: {config_name}")
                    
    def save_config(self, config_name: str, config_path: Optional[Path] = None) -> bool:
        """Save configuration to file."""
        try:
            if config_path is None:
                config_path = self.config_dir / f"{config_name}.yaml"
                
            config_data = self.get_config(config_name)
            if config_data is None:
                self.logger.error(f"Configuration {config_name} not found")
                return False
                
            with open(config_path, 'w') as file:
                yaml.dump(config_data, file, default_flow_style=False, indent=2)
                
            self.logger.info(f"Saved configuration {config_name} to {config_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save configuration {config_name}: {e}")
            return False
            
    def get_all_configs(self) -> Dict[str, Any]:
        """Get all loaded configurations."""
        with self.config_lock:
            return self.configs.copy()
            
    def get_config_info(self) -> Dict[str, Any]:
        """Get information about loaded configurations."""
        with self.config_lock:
            return {
                'loaded_configs': list(self.configs.keys()),
                'environment': self.environment,
                'config_dir': str(self.config_dir),
                'hot_reload_enabled': self.enable_hot_reload,
                'last_reload_time': datetime.fromtimestamp(self.last_reload_time).isoformat(),
                'watched_files': self.watched_files
            }
            
    def cleanup(self) -> None:
        """Clean up resources."""
        if self.observer:
            self.observer.stop()
            self.observer.join()
            self.logger.info("File watcher stopped")


# Factory functions for common configurations
def create_pipeline_config_manager(environment: str = "development") -> ConfigManager[PipelineConfig]:
    """Create a configuration manager for pipeline settings."""
    return ConfigManager[PipelineConfig](
        config_dir="configs",
        environment=environment,
        config_schema=PipelineConfig
    )


def create_model_config_manager(environment: str = "development") -> ConfigManager[ModelConfig]:
    """Create a configuration manager for model settings."""
    return ConfigManager[ModelConfig](
        config_dir="configs",
        environment=environment,
        config_schema=ModelConfig
    )


# Configuration validation utilities
def validate_config_against_schema(config_data: Dict[str, Any], schema_class: Type[BaseModel]) -> tuple[bool, Optional[str]]:
    """Validate configuration data against a Pydantic schema."""
    try:
        schema_class(**config_data)
        return True, None
    except ValidationError as e:
        return False, str(e)


# Example usage and default configurations
def create_default_configs():
    """Create default configuration files."""
    config_dir = Path("configs")
    config_dir.mkdir(exist_ok=True)
    
    # Pipeline configuration
    pipeline_config = {
        "default": {
            "batch_size": 1000,
            "n_jobs": -1,
            "memory_limit_gb": 8,
            "n_features": 7,
            "enable_numba": True,
            "mlflow_tracking_uri": None
        },
        "development": {
            "batch_size": 500,
            "n_trials": 10,
            "timeout_seconds": 300
        },
        "production": {
            "batch_size": 5000,
            "n_trials": 100,
            "timeout_seconds": 1800,
            "enable_model_registry": True
        }
    }
    
    # Model configuration
    model_config = {
        "default": {
            "algorithms": ["logistic_regression", "random_forest", "xgboost"],
            "use_smote": False,
            "optimization_metric": "f1_weighted"
        },
        "development": {
            "algorithms": ["logistic_regression", "random_forest"],
            "save_intermediate_models": False
        },
        "production": {
            "algorithms": ["logistic_regression", "random_forest", "gradient_boosting", "xgboost"],
            "model_compression": True,
            "save_intermediate_models": True
        }
    }
    
    # Save configurations
    with open(config_dir / "pipeline.yaml", 'w') as f:
        yaml.dump(pipeline_config, f, default_flow_style=False, indent=2)
        
    with open(config_dir / "model.yaml", 'w') as f:
        yaml.dump(model_config, f, default_flow_style=False, indent=2)
        
    print(f"Default configurations created in {config_dir}")


if __name__ == "__main__":
    # Create default configurations
    create_default_configs()
    
    # Example usage
    config_manager = create_pipeline_config_manager("development")
    
    # Get configuration
    pipeline_config = config_manager.get_config("pipeline")
    print(f"Pipeline config: {pipeline_config}")
    
    # Get nested configuration
    batch_size = config_manager.get_nested_config("pipeline.batch_size", default=1000)
    print(f"Batch size: {batch_size}")
    
    # Update configuration
    config_manager.update_config("pipeline", {"batch_size": 2000})
    
    # Get configuration info
    info = config_manager.get_config_info()
    print(f"Config info: {info}")
    
    # Cleanup
    config_manager.cleanup() 