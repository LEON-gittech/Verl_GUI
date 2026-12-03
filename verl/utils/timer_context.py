"""
Timer context manager for performance measurement in async mode.
Provides timing infrastructure similar to synchronous mode's _timer function.
Enhanced with hierarchical timing support for detailed performance monitoring.
"""

import time
import json
from contextlib import contextmanager
from typing import Dict, Optional, Any
from collections import defaultdict


@contextmanager
def TimerContext(name: str, timing_raw: Dict[str, float]):
    """
    Context manager for timing operations in async mode.
    
    Args:
        name: Name of the operation being timed
        timing_raw: Dictionary to store timing results
    """
    start_time = time.time()
    try:
        yield
    finally:
        end_time = time.time()
        timing_raw[name] = end_time - start_time


class NestedTimerContext:
    """
    Enhanced context manager for nested timing operations with hierarchical support.
    """
    
    def __init__(self, key: str, tracker: 'TimingTracker'):
        self.key = key
        self.tracker = tracker
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        self.tracker._active_timers[self.key] = self.start_time
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = time.time()
        duration = end_time - self.start_time
        self.tracker.record_timing(self.key, duration)
        # Remove from active timers
        self.tracker._active_timers.pop(self.key, None)


class TimingTracker:
    """
    Enhanced helper class for tracking multiple timing measurements with hierarchical support.
    
    Features:
    - Flat timing (backward compatible)
    - Hierarchical/nested timing with dot notation
    - JSON serialization
    - Aggregation and analysis methods
    """
    
    def __init__(self):
        self.timing_raw = {}
        self._active_timers = {}  # Track active nested timers
    
    def timer(self, name: str):
        """Get a timer context for the specified operation name."""
        return TimerContext(name, self.timing_raw)
    
    def start_nested_timer(self, key: str, parent_key: Optional[str] = None) -> 'NestedTimerContext':
        """
        Start a nested timer with hierarchical key support.
        
        Args:
            key: The timer key (e.g., 'generation.model_inference')
            parent_key: Optional parent key for auto-nesting
            
        Returns:
            NestedTimerContext: Context manager for the nested timer
        """
        full_key = f"{parent_key}.{key}" if parent_key else key
        return NestedTimerContext(full_key, self)
    
    def record_timing(self, key: str, duration: float):
        """Record a timing measurement for the given key."""
        self.timing_raw[key] = duration
    
    def get_timings(self) -> Dict[str, float]:
        """Get all recorded timings (backward compatible)."""
        return self.timing_raw.copy()
    
    def get_hierarchical_results(self) -> Dict[str, Any]:
        """
        Get timing results in hierarchical structure.
        
        Returns:
            Dict with nested structure based on dot notation keys
        """
        result = {}
        
        for key, value in self.timing_raw.items():
            keys = key.split('.')
            current = result
            
            # Navigate/create nested structure
            for k in keys[:-1]:
                if k not in current:
                    current[k] = {}
                current = current[k]
            
            # Set the final value
            current[keys[-1]] = value
            
        return result
    
    def get_flat_results(self) -> Dict[str, float]:
        """Get flat results (same as get_timings, for clarity)."""
        return self.timing_raw.copy()
    
    def to_json(self, hierarchical: bool = True, indent: int = 2) -> str:
        """
        Convert timing results to JSON string.
        
        Args:
            hierarchical: If True, return hierarchical structure; if False, return flat
            indent: JSON indentation level
            
        Returns:
            JSON string representation
        """
        data = self.get_hierarchical_results() if hierarchical else self.timing_raw
        return json.dumps(data, indent=indent)
    
    def get_aggregated_stats(self) -> Dict[str, Any]:
        """
        Get aggregated statistics from timing data.
        
        Returns:
            Dictionary with aggregated statistics
        """
        if not self.timing_raw:
            return {}
            
        values = list(self.timing_raw.values())
        return {
            'total_operations': len(values),
            'total_time': sum(values),
            'avg_time': sum(values) / len(values),
            'max_time': max(values),
            'min_time': min(values),
            'max_operation': max(self.timing_raw.items(), key=lambda x: x[1])[0],
            'min_operation': min(self.timing_raw.items(), key=lambda x: x[1])[0],
        }
    
    def reset(self):
        """Reset all timing measurements."""
        self.timing_raw.clear()
        self._active_timers.clear()
    
    def log_summary(self, logger_func=print, hierarchical: bool = False):
        """
        Log a summary of all timings.
        
        Args:
            logger_func: Function to use for logging
            hierarchical: If True, log hierarchical view
        """
        if self.timing_raw:
            if hierarchical:
                logger_func("Hierarchical timing summary:")
                logger_func(self.to_json(hierarchical=True))
            else:
                timing_summary = ", ".join([f"{name}: {time:.3f}s" for name, time in self.timing_raw.items()])
                logger_func(f"Timing summary: {timing_summary}")
        else:
            logger_func("No timing data recorded") 