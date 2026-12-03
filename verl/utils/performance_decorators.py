"""
Performance monitoring decorators for automatic timing and data collection.
Provides transparent monitoring capabilities with minimal code changes.
"""

import time
import functools
import threading
from typing import Callable, Any, Optional, Dict
from contextlib import contextmanager


# Global registry for performance loggers
_performance_loggers = {}
_logger_lock = threading.Lock()


def set_performance_logger(logger_id: str, logger):
    """
    Register a performance logger for use by decorators.
    
    Args:
        logger_id: Unique identifier for the logger
        logger: PerformanceLogger instance
    """
    with _logger_lock:
        _performance_loggers[logger_id] = logger


def get_performance_logger(logger_id: str = "default"):
    """
    Get a registered performance logger.
    
    Args:
        logger_id: Logger identifier
        
    Returns:
        PerformanceLogger instance or None
    """
    with _logger_lock:
        return _performance_loggers.get(logger_id)


def monitor_performance(
    stage: str,
    operation: str,
    logger_id: str = "default",
    enabled: bool = True,
    capture_exceptions: bool = True
):
    """
    Decorator for monitoring performance of functions/methods.
    
    Args:
        stage: Stage identifier (env_preparation/rollout_execution/task_evaluation)
        operation: Operation name (will be combined with stage)
        logger_id: Performance logger to use
        enabled: Whether monitoring is enabled
        capture_exceptions: Whether to capture exception handling time
        
    Usage:
        @monitor_performance("rollout_execution", "generation.model_inference")
        def generate_sequences(self, ...):
            pass
    """
    def decorator(func: Callable) -> Callable:
        if not enabled:
            return func
            
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_performance_logger(logger_id)
            if not logger:
                return func(*args, **kwargs)
            
            # Construct the full metric key
            metric_key = f"{stage}.{operation}"
            
            start_time = time.time()
            exception_start = None
            
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                if capture_exceptions:
                    exception_start = time.time()
                raise
            finally:
                end_time = time.time()
                duration = end_time - start_time
                
                # Record main timing
                logger.record_metric(metric_key, duration, stage)
                
                # Record exception handling time if applicable
                if exception_start is not None:
                    exception_duration = end_time - exception_start
                    logger.record_metric(f"{metric_key}.exception_handling", exception_duration, stage)
                    
        return wrapper
    return decorator


def monitor_target_worker_operation(
    operation: str,
    task_id_param: str = "task_id",
    worker_id_param: str = "worker_id",
    logger_id: str = "default",
    enabled: bool = True
):
    """
    Decorator for monitoring target worker operations with unified monitoring.
    
    All tasks: records detailed metric-level timings
    
    Args:
        operation: Operation name (e.g., "evaluation.metric_execution")
        task_id_param: Parameter name that contains task ID
        worker_id_param: Parameter name that contains worker ID
        logger_id: Performance logger to use
        enabled: Whether monitoring is enabled
        
    Usage:
        @monitor_target_worker_operation("evaluation.metric_execution", "task_id")
        def execute_metric(self, task_id, ...):
            pass
    """
    def decorator(func: Callable) -> Callable:
        if not enabled:
            return func
            
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_performance_logger(logger_id)
            if not logger:
                return func(*args, **kwargs)
            
            # Extract task ID and worker ID from function parameters
            task_id = None
            worker_id = None
            
            # Try to get from kwargs first
            if task_id_param in kwargs:
                task_id = kwargs[task_id_param]
            if worker_id_param in kwargs:
                worker_id = kwargs[worker_id_param]
            
            # Try to get from args based on function signature
            if task_id is None or worker_id is None:
                import inspect
                sig = inspect.signature(func)
                param_names = list(sig.parameters.keys())
                
                if task_id is None and task_id_param in param_names:
                    param_index = param_names.index(task_id_param)
                    if param_index < len(args):
                        task_id = args[param_index]
                
                if worker_id is None and worker_id_param in param_names:
                    param_index = param_names.index(worker_id_param)
                    if param_index < len(args):
                        worker_id = args[param_index]
            
            # Construct the metric key
            if task_id and worker_id:
                # Extract short task ID for detailed tracking
                short_task_id = str(task_id)[:8] if isinstance(task_id, str) else str(task_id)
                metric_key = f"target_worker.{short_task_id}.{operation}"
            elif task_id:
                short_task_id = str(task_id)[:8] if isinstance(task_id, str) else str(task_id)
                metric_key = f"target_worker.{short_task_id}.{operation}"
            else:
                metric_key = f"target_worker.unknown.{operation}"
            
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                end_time = time.time()
                duration = end_time - start_time
                logger.record_metric(metric_key, duration, "target_worker")
                
        return wrapper
    return decorator


def monitor_worker_operation(
    stage: str,
    operation: str,
    worker_id_param: str = "worker_id",
    logger_id: str = "default",
    enabled: bool = True
):
    """
    Decorator for monitoring worker-specific operations.
    Updated to avoid confusion with target_worker operations.
    
    Args:
        stage: Stage identifier (env_preparation/rollout_execution/post_processing)
        operation: Operation name
        worker_id_param: Parameter name that contains worker ID
        logger_id: Performance logger to use
        enabled: Whether monitoring is enabled
        
    Usage:
        @monitor_worker_operation("post_processing", "data_collection", "worker_idx")
        def collect_worker_data(self, worker_idx, ...):
            pass
    """
    def decorator(func: Callable) -> Callable:
        if not enabled:
            return func
            
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_performance_logger(logger_id)
            if not logger:
                return func(*args, **kwargs)
            
            # Extract worker ID from function parameters
            worker_id = None
            
            # Try to get from kwargs first
            if worker_id_param in kwargs:
                worker_id = kwargs[worker_id_param]
            else:
                # Try to get from args based on function signature
                import inspect
                sig = inspect.signature(func)
                param_names = list(sig.parameters.keys())
                
                if worker_id_param in param_names:
                    param_index = param_names.index(worker_id_param)
                    if param_index < len(args):
                        worker_id = args[param_index]
            
            # Construct the metric key with worker ID
            if worker_id is not None:
                metric_key = f"{stage}.worker_{worker_id}.{operation}"
            else:
                metric_key = f"{stage}.{operation}"
            
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                end_time = time.time()
                duration = end_time - start_time
                logger.record_metric(metric_key, duration, stage)
                
        return wrapper
    return decorator


def monitor_io_operation(
    io_type: str,
    stage: str = "target_worker",
    logger_id: str = "default",
    enabled: bool = True,
    track_size: bool = True
):
    """
    Decorator for monitoring IO operations with detailed metrics.
    Updated to work with target_worker paradigm.
    
    Args:
        io_type: Type of IO operation (vm_file/chrome_data/database_query/etc.)
        stage: Stage identifier (defaults to target_worker)
        logger_id: Performance logger to use
        enabled: Whether monitoring is enabled
        track_size: Whether to track data size metrics
        
    Usage:
        @monitor_io_operation("vm_file", track_size=True)
        def get_vm_file(self, task_id, file_path, ...):
            return file_content, file_size
    """
    def decorator(func: Callable) -> Callable:
        if not enabled:
            return func
            
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_performance_logger(logger_id)
            if not logger:
                return func(*args, **kwargs)
            
            # Extract task ID if available (from args or kwargs)
            task_id = None
            if 'task_id' in kwargs:
                task_id = kwargs['task_id']
            elif args and hasattr(args[0], '_task_id'):
                task_id = args[0]._task_id
            elif len(args) >= 2 and isinstance(args[1], str):
                # Assume second argument might be task_id
                task_id = args[1]
            
            # Construct base metric key
            if task_id:
                short_task_id = str(task_id)[:8] if isinstance(task_id, str) else str(task_id)
                base_key = f"{stage}.{short_task_id}.evaluation.io.{io_type}"
            else:
                base_key = f"{stage}.unknown.evaluation.io.{io_type}"
            
            start_time = time.time()
            io_details = {}
            
            try:
                result = func(*args, **kwargs)
                
                # Track size information if requested and available
                if track_size and result is not None:
                    if isinstance(result, tuple) and len(result) >= 2:
                        # Assume second element is size
                        size = result[1]
                        if isinstance(size, (int, float)):
                            io_details["bytes_transferred"] = size
                    elif hasattr(result, '__len__'):
                        io_details["items_processed"] = len(result)
                
                return result
                
            except Exception as e:
                # Record failed operation
                io_details["operation_failed"] = True
                io_details["error_type"] = type(e).__name__
                raise
            finally:
                end_time = time.time()
                duration = end_time - start_time
                
                # Record timing - will be processed by logger's intelligent aggregation
                logger.record_metric(f"{base_key}.duration", duration, stage)
                
                # Record IO details if available
                if io_details:
                    logger.update_target_worker_details({f"{base_key}.details": io_details})
                    
        return wrapper
    return decorator


def monitor_step_operation(
    operation: str,
    stage: str = "rollout_execution",
    logger_id: str = "default",
    enabled: bool = True
):
    """
    Decorator for monitoring step-specific operations in rollout loops.
    
    Args:
        operation: Operation name
        stage: Stage identifier
        logger_id: Performance logger to use
        enabled: Whether monitoring is enabled
        
    Usage:
        @monitor_step_operation("generation.model_inference")
        def generate_step(self, step_idx, ...):
            pass
    """
    def decorator(func: Callable) -> Callable:
        if not enabled:
            return func
            
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_performance_logger(logger_id)
            if not logger:
                return func(*args, **kwargs)
            
            # Extract step index if available
            step_idx = None
            if 'step_idx' in kwargs:
                step_idx = kwargs['step_idx']
            elif len(args) >= 2 and isinstance(args[1], int):
                step_idx = args[1]
            
            # Construct metric key
            if step_idx is not None:
                metric_key = f"{stage}.step_{step_idx}.{operation}"
            else:
                metric_key = f"{stage}.{operation}"
            
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                end_time = time.time()
                duration = end_time - start_time
                logger.record_metric(metric_key, duration, stage)
                
        return wrapper
    return decorator


@contextmanager
def performance_context(
    metric_key: str,
    stage: str = "unknown",
    logger_id: str = "default",
    enabled: bool = True
):
    """
    Context manager for ad-hoc performance monitoring.
    
    Args:
        metric_key: Metric key to record
        stage: Stage identifier
        logger_id: Performance logger to use
        enabled: Whether monitoring is enabled
        
    Usage:
        with performance_context("custom_operation", "rollout_execution"):
            # do something
            pass
    """
    if not enabled:
        yield
        return
        
    logger = get_performance_logger(logger_id)
    if not logger:
        yield
        return
    
    start_time = time.time()
    try:
        yield
    finally:
        end_time = time.time()
        duration = end_time - start_time
        logger.record_metric(metric_key, duration, stage)


class PerformanceMonitor:
    """
    Class-based performance monitor for more complex scenarios.
    """
    
    def __init__(self, logger_id: str = "default", enabled: bool = True):
        self.logger_id = logger_id
        self.enabled = enabled
        self._active_timers = {}
    
    def start_timer(self, key: str, stage: str = "unknown"):
        """Start a named timer."""
        if not self.enabled:
            return
            
        self._active_timers[key] = {
            'start_time': time.time(),
            'stage': stage
        }
    
    def end_timer(self, key: str):
        """End a named timer and record the result."""
        if not self.enabled or key not in self._active_timers:
            return
            
        timer_info = self._active_timers.pop(key)
        duration = time.time() - timer_info['start_time']
        
        logger = get_performance_logger(self.logger_id)
        if logger:
            logger.record_metric(key, duration, timer_info['stage'])
    
    @contextmanager
    def timer_context(self, key: str, stage: str = "unknown"):
        """Context manager for timing operations."""
        self.start_timer(key, stage)
        try:
            yield
        finally:
            self.end_timer(key) 