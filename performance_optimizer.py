"""
Advanced Performance Optimizer for MediWatch Pipeline 5.2.0

This module provides comprehensive performance optimizations including:
- GPU acceleration support
- Advanced memory management
- Distributed computing capabilities
- Intelligent data streaming
- Performance profiling and monitoring
"""

import os
import gc
import psutil
import time
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Callable
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
from functools import wraps
import pickle
import json

# GPU support imports
try:
    import cupy as cp
    import cudf
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

# Memory profiling
try:
    from memory_profiler import profile
    MEMORY_PROFILER_AVAILABLE = True
except ImportError:
    MEMORY_PROFILER_AVAILABLE = False

# Distributed computing
try:
    import dask.dataframe as dd
    from dask.distributed import Client, LocalCluster
    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False

from utils import setup_logger


@dataclass
class PerformanceConfig:
    """Configuration for performance optimizations."""
    enable_gpu: bool = GPU_AVAILABLE
    enable_distributed: bool = False
    max_memory_gb: float = 8.0
    batch_size: int = 1000
    n_workers: int = mp.cpu_count()
    cache_size_mb: int = 512
    enable_profiling: bool = False
    streaming_threshold_gb: float = 2.0


class GPUAccelerator:
    """GPU acceleration for data processing and model training."""
    
    def __init__(self):
        self.available = GPU_AVAILABLE
        self.logger = setup_logger(__name__, "output/logs", "gpu_accelerator")
        
        if self.available:
            self.logger.info(f"GPU acceleration available with {cp.cuda.runtime.getDeviceCount()} GPU(s)")
        else:
            self.logger.info("GPU acceleration not available (CuPy not installed)")
    
    def to_gpu(self, data: Union[np.ndarray, pd.DataFrame]) -> Union[cp.ndarray, Any]:
        """Move data to GPU memory."""
        if not self.available:
            return data
            
        try:
            if isinstance(data, pd.DataFrame):
                return cudf.from_pandas(data)
            elif isinstance(data, np.ndarray):
                return cp.asarray(data)
            return data
        except Exception as e:
            self.logger.warning(f"Failed to move data to GPU: {e}")
            return data
    
    def to_cpu(self, data: Union[cp.ndarray, Any]) -> Union[np.ndarray, pd.DataFrame]:
        """Move data back to CPU memory."""
        if not self.available:
            return data
            
        try:
            if hasattr(data, 'to_pandas'):
                return data.to_pandas()
            elif hasattr(data, 'get'):
                return data.get()
            return data
        except Exception as e:
            self.logger.warning(f"Failed to move data to CPU: {e}")
            return data
    
    def accelerate_computation(self, func: Callable, *args, **kwargs) -> Any:
        """Accelerate computation using GPU if available."""
        if not self.available:
            return func(*args, **kwargs)
        
        try:
            # Move inputs to GPU
            gpu_args = [self.to_gpu(arg) for arg in args]
            gpu_kwargs = {k: self.to_gpu(v) for k, v in kwargs.items()}
            
            # Perform computation
            result = func(*gpu_args, **gpu_kwargs)
            
            # Move result back to CPU
            return self.to_cpu(result)
        except Exception as e:
            self.logger.warning(f"GPU computation failed, falling back to CPU: {e}")
            return func(*args, **kwargs)


class MemoryOptimizer:
    """Advanced memory management and optimization."""
    
    def __init__(self, config: PerformanceConfig):
        self.config = config
        self.logger = setup_logger(__name__, "output/logs", "memory_optimizer")
        self.peak_memory = 0
        self.memory_tracking = []
    
    def monitor_memory(self) -> Dict[str, float]:
        """Monitor current memory usage."""
        memory_info = psutil.virtual_memory()
        process = psutil.Process()
        process_memory = process.memory_info()
        
        stats = {
            'total_gb': memory_info.total / (1024**3),
            'available_gb': memory_info.available / (1024**3),
            'used_gb': memory_info.used / (1024**3),
            'percent': memory_info.percent,
            'process_rss_gb': process_memory.rss / (1024**3),
            'process_vms_gb': process_memory.vms / (1024**3)
        }
        
        self.peak_memory = max(self.peak_memory, stats['process_rss_gb'])
        self.memory_tracking.append(stats)
        
        return stats
    
    def optimize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize DataFrame memory usage through dtype optimization."""
        original_memory = df.memory_usage(deep=True).sum() / (1024**2)
        
        # Optimize numeric columns
        for col in df.select_dtypes(include=['int64']).columns:
            df[col] = pd.to_numeric(df[col], downcast='integer')
        
        for col in df.select_dtypes(include=['float64']).columns:
            df[col] = pd.to_numeric(df[col], downcast='float')
        
        # Optimize categorical columns
        for col in df.select_dtypes(include=['object']).columns:
            if df[col].nunique() / len(df) < 0.5:  # If less than 50% unique values
                df[col] = df[col].astype('category')
        
        optimized_memory = df.memory_usage(deep=True).sum() / (1024**2)
        reduction = (original_memory - optimized_memory) / original_memory * 100
        
        self.logger.info(f"Memory optimization: {original_memory:.1f}MB -> {optimized_memory:.1f}MB "
                        f"({reduction:.1f}% reduction)")
        
        return df
    
    def chunk_dataframe(self, df: pd.DataFrame, chunk_size: Optional[int] = None) -> List[pd.DataFrame]:
        """Split DataFrame into memory-efficient chunks."""
        if chunk_size is None:
            # Calculate optimal chunk size based on available memory
            memory_per_row = df.memory_usage(deep=True).sum() / len(df)
            available_memory = psutil.virtual_memory().available
            target_memory = min(available_memory * 0.1, self.config.max_memory_gb * 1024**3)
            chunk_size = max(1000, int(target_memory / memory_per_row))
        
        chunks = []
        for i in range(0, len(df), chunk_size):
            chunks.append(df.iloc[i:i + chunk_size].copy())
        
        self.logger.info(f"Split DataFrame into {len(chunks)} chunks of size ~{chunk_size}")
        return chunks
    
    def cleanup_memory(self) -> None:
        """Force garbage collection and memory cleanup."""
        before = self.monitor_memory()['process_rss_gb']
        
        # Force garbage collection
        gc.collect()
        
        # Additional cleanup for GPU memory if available
        if GPU_AVAILABLE:
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except:
                pass
        
        after = self.monitor_memory()['process_rss_gb']
        freed = before - after
        
        if freed > 0.1:  # Only log if significant memory was freed
            self.logger.info(f"Memory cleanup freed {freed:.1f}GB")


class DataStreamer:
    """Efficient data streaming for large datasets."""
    
    def __init__(self, config: PerformanceConfig):
        self.config = config
        self.logger = setup_logger(__name__, "output/logs", "data_streamer")
    
    def stream_csv(self, filepath: Union[str, Path], chunk_size: int = 10000) -> pd.DataFrame:
        """Stream large CSV files in chunks."""
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        file_size_gb = filepath.stat().st_size / (1024**3)
        
        if file_size_gb < self.config.streaming_threshold_gb:
            # Small file, load normally
            return pd.read_csv(filepath)
        
        self.logger.info(f"Streaming large file ({file_size_gb:.1f}GB) in chunks")
        
        # Read file in chunks and process
        chunks = []
        for chunk in pd.read_csv(filepath, chunksize=chunk_size):
            # Process chunk if needed
            processed_chunk = self._process_chunk(chunk)
            chunks.append(processed_chunk)
        
        # Combine chunks
        result = pd.concat(chunks, ignore_index=True)
        self.logger.info(f"Streamed and combined {len(chunks)} chunks")
        
        return result
    
    def _process_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Process individual chunk (can be overridden)."""
        # Basic processing - can be extended
        return chunk


class DistributedComputer:
    """Distributed computing capabilities using Dask."""
    
    def __init__(self, config: PerformanceConfig):
        self.config = config
        self.logger = setup_logger(__name__, "output/logs", "distributed_computer")
        self.client = None
        self.cluster = None
        
        if DASK_AVAILABLE and config.enable_distributed:
            self._setup_cluster()
    
    def _setup_cluster(self) -> None:
        """Set up Dask cluster for distributed computing."""
        try:
            self.cluster = LocalCluster(
                n_workers=self.config.n_workers,
                threads_per_worker=2,
                memory_limit=f"{self.config.max_memory_gb / self.config.n_workers}GB"
            )
            self.client = Client(self.cluster)
            self.logger.info(f"Started Dask cluster with {self.config.n_workers} workers")
        except Exception as e:
            self.logger.error(f"Failed to setup Dask cluster: {e}")
            self.client = None
            self.cluster = None
    
    def distribute_computation(self, func: Callable, data_list: List[Any]) -> List[Any]:
        """Distribute computation across workers."""
        if not self.client:
            # Fallback to serial processing
            return [func(data) for data in data_list]
        
        try:
            # Submit tasks to cluster
            futures = self.client.map(func, data_list)
            results = self.client.gather(futures)
            return results
        except Exception as e:
            self.logger.warning(f"Distributed computation failed: {e}")
            return [func(data) for data in data_list]
    
    def close(self) -> None:
        """Close Dask cluster."""
        if self.client:
            self.client.close()
        if self.cluster:
            self.cluster.close()


class PerformanceProfiler:
    """Performance profiling and monitoring."""
    
    def __init__(self, config: PerformanceConfig):
        self.config = config
        self.logger = setup_logger(__name__, "output/logs", "performance_profiler")
        self.profiles = {}
        self.enabled = config.enable_profiling
    
    def profile_function(self, name: str):
        """Decorator for profiling function performance."""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                if not self.enabled:
                    return func(*args, **kwargs)
                
                # Memory before
                memory_before = psutil.Process().memory_info().rss / (1024**2)
                start_time = time.time()
                
                try:
                    result = func(*args, **kwargs)
                except Exception as e:
                    self.logger.error(f"Function {name} failed: {e}")
                    raise
                finally:
                    # Performance metrics
                    end_time = time.time()
                    memory_after = psutil.Process().memory_info().rss / (1024**2)
                    
                    profile_data = {
                        'execution_time': end_time - start_time,
                        'memory_before_mb': memory_before,
                        'memory_after_mb': memory_after,
                        'memory_delta_mb': memory_after - memory_before,
                        'timestamp': time.time()
                    }
                    
                    self.profiles[name] = profile_data
                    self.logger.info(f"{name}: {profile_data['execution_time']:.2f}s, "
                                   f"Memory: +{profile_data['memory_delta_mb']:.1f}MB")
                
                return result
            return wrapper
        return decorator
    
    def save_profiles(self, output_path: str) -> None:
        """Save performance profiles to file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.profiles, f, indent=2)
        
        self.logger.info(f"Saved performance profiles to {output_path}")


class PerformanceOptimizer:
    """Main performance optimizer orchestrating all optimizations."""
    
    def __init__(self, config: Optional[PerformanceConfig] = None):
        self.config = config or PerformanceConfig()
        self.logger = setup_logger(__name__, "output/logs", "performance_optimizer")
        
        # Initialize components
        self.gpu_accelerator = GPUAccelerator()
        self.memory_optimizer = MemoryOptimizer(self.config)
        self.data_streamer = DataStreamer(self.config)
        self.distributed_computer = DistributedComputer(self.config)
        self.profiler = PerformanceProfiler(self.config)
        
        self.logger.info("Performance Optimizer initialized")
        self._log_system_info()
    
    def _log_system_info(self) -> None:
        """Log system information for optimization context."""
        memory_stats = self.memory_optimizer.monitor_memory()
        
        self.logger.info("=== System Information ===")
        self.logger.info(f"CPU cores: {mp.cpu_count()}")
        self.logger.info(f"Total memory: {memory_stats['total_gb']:.1f}GB")
        self.logger.info(f"Available memory: {memory_stats['available_gb']:.1f}GB")
        self.logger.info(f"GPU available: {self.gpu_accelerator.available}")
        self.logger.info(f"Distributed computing: {self.config.enable_distributed}")
    
    def optimize_dataframe(self, df: pd.DataFrame, use_gpu: bool = False) -> pd.DataFrame:
        """Apply comprehensive DataFrame optimizations."""
        self.logger.info("Optimizing DataFrame...")
        
        # Memory optimization
        df = self.memory_optimizer.optimize_dataframe(df)
        
        # GPU acceleration if requested and available
        if use_gpu and self.gpu_accelerator.available:
            df = self.gpu_accelerator.to_gpu(df)
        
        return df
    
    def load_data_optimized(self, filepath: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load data with optimal performance strategy."""
        filepath = Path(filepath)
        
        # Use streaming for large files
        df = self.data_streamer.stream_csv(filepath, **kwargs)
        
        # Apply optimizations
        df = self.optimize_dataframe(df)
        
        return df
    
    def parallel_apply(self, func: Callable, data_list: List[Any], use_distributed: bool = False) -> List[Any]:
        """Apply function in parallel with optimal strategy."""
        if use_distributed and self.distributed_computer.client:
            return self.distributed_computer.distribute_computation(func, data_list)
        
        # Use ThreadPoolExecutor for I/O bound tasks
        with ThreadPoolExecutor(max_workers=self.config.n_workers) as executor:
            results = list(executor.map(func, data_list))
        
        return results
    
    def cleanup(self) -> None:
        """Clean up resources and save performance data."""
        self.memory_optimizer.cleanup_memory()
        self.distributed_computer.close()
        
        # Save profiling data
        if self.profiler.enabled:
            self.profiler.save_profiles("output/performance/profiles.json")
        
        self.logger.info(f"Peak memory usage: {self.memory_optimizer.peak_memory:.1f}GB")


# Convenience decorators
def optimize_performance(config: Optional[PerformanceConfig] = None):
    """Decorator to automatically optimize function performance."""
    optimizer = PerformanceOptimizer(config)
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            profiled_func = optimizer.profiler.profile_function(func.__name__)(func)
            return profiled_func(*args, **kwargs)
        return wrapper
    return decorator


def gpu_accelerated(func):
    """Decorator to automatically use GPU acceleration if available."""
    accelerator = GPUAccelerator()
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        return accelerator.accelerate_computation(func, *args, **kwargs)
    return wrapper


# Example usage
if __name__ == "__main__":
    # Initialize optimizer
    config = PerformanceConfig(
        enable_gpu=True,
        enable_distributed=True,
        max_memory_gb=16.0,
        enable_profiling=True
    )
    
    optimizer = PerformanceOptimizer(config)
    
    # Example: Optimize DataFrame
    df = pd.DataFrame({
        'feature1': np.random.rand(100000),
        'feature2': np.random.rand(100000),
        'category': np.random.choice(['A', 'B', 'C'], 100000)
    })
    
    optimized_df = optimizer.optimize_dataframe(df)
    print(f"Optimized DataFrame memory usage")
    
    # Cleanup
    optimizer.cleanup()