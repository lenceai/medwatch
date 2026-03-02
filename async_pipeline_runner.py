"""
Async Pipeline Runner for Enhanced Performance
Enables concurrent execution of independent pipeline steps.
"""

import asyncio
import logging
from pathlib import Path
from typing import Dict, List, Optional, Callable, Any, Union
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import time
from dataclasses import dataclass
from functools import wraps

try:
    import aiofiles
    import psutil
    ASYNC_DEPS_AVAILABLE = True
except ImportError:
    ASYNC_DEPS_AVAILABLE = False

from utils import setup_logger


@dataclass
class PipelineStep:
    """Configuration for a pipeline step."""
    name: str
    func: Callable
    dependencies: List[str]
    cpu_intensive: bool = False
    io_intensive: bool = False
    max_workers: Optional[int] = None


class AsyncPipelineRunner:
    """Enhanced async pipeline runner with intelligent resource management."""
    
    def __init__(self, max_workers: Optional[int] = None, enable_monitoring: bool = True):
        """Initialize the async pipeline runner.
        
        Args:
            max_workers: Maximum number of worker threads/processes
            enable_monitoring: Whether to enable resource monitoring
        """
        if not ASYNC_DEPS_AVAILABLE:
            raise ImportError("psutil is required for AsyncPipelineRunner")
            
        self.max_workers = max_workers or min(32, (psutil.cpu_count() or 1) + 4)
        self.enable_monitoring = enable_monitoring
        self.logger = setup_logger(__name__, str(Path("output/logs")), "async_pipeline")
        
        # Resource monitors
        self.thread_executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self.process_executor = ProcessPoolExecutor(max_workers=psutil.cpu_count())
        
        # Step registry and results
        self.steps: Dict[str, PipelineStep] = {}
        self.results: Dict[str, Any] = {}
        self.step_durations: Dict[str, float] = {}
        
    async def register_step(self, step: PipelineStep) -> None:
        """Register a pipeline step."""
        self.steps[step.name] = step
        self.logger.info(f"Registered step: {step.name}")
        
    async def run_pipeline(self, step_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run the pipeline with optimal concurrency.
        
        Args:
            step_names: Specific steps to run (None for all)
            
        Returns:
            Dictionary of step results
        """
        if step_names is None:
            step_names = list(self.steps.keys())
            
        # Build dependency graph
        dependency_graph = self._build_dependency_graph(step_names)
        
        # Execute steps in optimal order
        execution_plan = self._create_execution_plan(dependency_graph)
        
        self.logger.info(f"Executing pipeline with {len(execution_plan)} batches")
        
        total_start = time.time()
        
        for batch_idx, batch in enumerate(execution_plan):
            batch_start = time.time()
            self.logger.info(f"Executing batch {batch_idx + 1}: {batch}")
            
            # Run batch concurrently
            tasks = []
            for step_name in batch:
                task = self._execute_step_async(step_name)
                tasks.append(task)
                
            # Wait for all steps in batch to complete
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Process results and handle exceptions
            for step_name, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    self.logger.error(f"Step {step_name} failed: {result}")
                    raise result
                else:
                    self.results[step_name] = result
                    
            batch_duration = time.time() - batch_start
            self.logger.info(f"Batch {batch_idx + 1} completed in {batch_duration:.2f}s")
            
        total_duration = time.time() - total_start
        self.logger.info(f"Pipeline completed in {total_duration:.2f}s")
        
        # Log performance summary
        await self._log_performance_summary()
        
        return self.results
        
    async def _execute_step_async(self, step_name: str) -> Any:
        """Execute a single step asynchronously."""
        step = self.steps[step_name]
        start_time = time.time()
        
        self.logger.info(f"Starting step: {step_name}")
        
        # Monitor resources if enabled
        if self.enable_monitoring:
            asyncio.create_task(self._monitor_step_resources(step_name))
            
        try:
            # Choose execution strategy based on step characteristics
            if step.cpu_intensive:
                # Use process pool for CPU-intensive tasks
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    self.process_executor, 
                    self._run_step_with_dependencies, 
                    step
                )
            elif step.io_intensive:
                # Use thread pool for I/O intensive tasks
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    self.thread_executor, 
                    self._run_step_with_dependencies, 
                    step
                )
            else:
                # Run directly for lightweight tasks
                result = self._run_step_with_dependencies(step)
                
            duration = time.time() - start_time
            self.step_durations[step_name] = duration
            self.logger.info(f"Completed step {step_name} in {duration:.2f}s")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Step {step_name} failed: {str(e)}")
            raise
            
    def _run_step_with_dependencies(self, step: PipelineStep) -> Any:
        """Execute step with its dependencies resolved."""
        # Gather dependency results
        dep_results = {}
        for dep_name in step.dependencies:
            if dep_name in self.results:
                dep_results[dep_name] = self.results[dep_name]
                
        # Execute the step function
        if dep_results:
            return step.func(**dep_results)
        else:
            return step.func()
            
    def _build_dependency_graph(self, step_names: List[str]) -> Dict[str, List[str]]:
        """Build dependency graph for given steps."""
        graph = {}
        for step_name in step_names:
            if step_name in self.steps:
                graph[step_name] = self.steps[step_name].dependencies
            else:
                self.logger.warning(f"Step {step_name} not found in registry")
                
        return graph
        
    def _create_execution_plan(self, dependency_graph: Dict[str, List[str]]) -> List[List[str]]:
        """Create optimal execution plan using topological sorting."""
        # Simple topological sort implementation
        in_degree = {step: 0 for step in dependency_graph}
        
        # Calculate in-degrees
        for step, deps in dependency_graph.items():
            for dep in deps:
                if dep in in_degree:
                    in_degree[step] += 1
                    
        execution_plan = []
        remaining_steps = set(dependency_graph.keys())
        
        while remaining_steps:
            # Find steps with no dependencies
            ready_steps = [
                step for step in remaining_steps 
                if in_degree[step] == 0
            ]
            
            if not ready_steps:
                raise ValueError("Circular dependency detected in pipeline")
                
            execution_plan.append(ready_steps)
            
            # Remove ready steps and update in-degrees
            for step in ready_steps:
                remaining_steps.remove(step)
                for other_step in remaining_steps:
                    if step in dependency_graph[other_step]:
                        in_degree[other_step] -= 1
                        
        return execution_plan
        
    async def _monitor_step_resources(self, step_name: str) -> None:
        """Monitor resource usage during step execution."""
        initial_memory = psutil.virtual_memory().percent
        peak_memory = initial_memory
        
        while step_name not in self.results:
            await asyncio.sleep(1)
            current_memory = psutil.virtual_memory().percent
            peak_memory = max(peak_memory, current_memory)
            
            if current_memory > 90:
                self.logger.warning(f"High memory usage during {step_name}: {current_memory:.1f}%")
                
        memory_increase = peak_memory - initial_memory
        if memory_increase > 10:
            self.logger.info(f"Step {step_name} increased memory usage by {memory_increase:.1f}%")
            
    async def _log_performance_summary(self) -> None:
        """Log performance summary of the pipeline run."""
        if not self.step_durations:
            return
            
        total_time = sum(self.step_durations.values())
        slowest_step = max(self.step_durations.items(), key=lambda x: x[1])
        
        self.logger.info("=== Pipeline Performance Summary ===")
        self.logger.info(f"Total execution time: {total_time:.2f}s")
        self.logger.info(f"Slowest step: {slowest_step[0]} ({slowest_step[1]:.2f}s)")
        
        # Log step durations sorted by time
        sorted_steps = sorted(self.step_durations.items(), key=lambda x: x[1], reverse=True)
        for step_name, duration in sorted_steps:
            percentage = (duration / total_time) * 100
            self.logger.info(f"  {step_name}: {duration:.2f}s ({percentage:.1f}%)")
            
    async def cleanup(self) -> None:
        """Clean up resources."""
        self.thread_executor.shutdown(wait=True)
        self.process_executor.shutdown(wait=True)
        self.logger.info("Pipeline runner cleanup completed")


# Decorators for easy step registration
def pipeline_step(name: str, dependencies: Optional[List[str]] = None, cpu_intensive: bool = False, 
                 io_intensive: bool = False):
    """Decorator to register a function as a pipeline step."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
            
        # Store step metadata
        wrapper._step_config = PipelineStep(
            name=name,
            func=func,
            dependencies=dependencies or [],
            cpu_intensive=cpu_intensive,
            io_intensive=io_intensive
        )
        return wrapper
    return decorator


# Async context manager for pipeline execution
class AsyncPipelineContext:
    """Context manager for async pipeline execution."""
    
    def __init__(self, **kwargs):
        self.runner = AsyncPipelineRunner(**kwargs)
        
    async def __aenter__(self):
        return self.runner
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.runner.cleanup()


# Example usage functions
async def example_async_pipeline():
    """Example of how to use the async pipeline runner."""
    
    @pipeline_step("data_download", cpu_intensive=False, io_intensive=True)
    def download_data():
        # Simulate data download
        time.sleep(2)
        return "data_downloaded"
        
    @pipeline_step("data_processing", dependencies=["data_download"], cpu_intensive=True)
    def process_data(data_download):
        # Simulate CPU-intensive processing
        time.sleep(3)
        return "data_processed"
        
    @pipeline_step("feature_engineering", dependencies=["data_processing"], cpu_intensive=True)
    def engineer_features(data_processing):
        # Simulate feature engineering
        time.sleep(2)
        return "features_ready"
        
    @pipeline_step("model_training", dependencies=["feature_engineering"], cpu_intensive=True)
    def train_model(feature_engineering):
        # Simulate model training
        time.sleep(4)
        return "model_trained"
        
    async with AsyncPipelineContext() as runner:
        # Register steps
        for func in [download_data, process_data, engineer_features, train_model]:
            await runner.register_step(func._step_config)
            
        # Run pipeline
        results = await runner.run_pipeline()
        return results


if __name__ == "__main__":
    asyncio.run(example_async_pipeline()) 