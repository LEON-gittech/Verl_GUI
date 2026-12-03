"""
Performance logging infrastructure for rollout monitoring.
Provides structured logging with memory-only storage and single final write.
Time-only mode: Collects timing metrics including target worker evaluation details.
Focus on target_worker metrics rather than task_evaluation (which was redundant).
"""

import os
import json
import time
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, Optional
from contextlib import contextmanager
import threading
from collections import defaultdict


class PerformanceLogger:
    """
    Performance logger with enhanced target_worker handling.
    Memory-only mode with intelligent target worker metric aggregation.
    """
    
    # All tasks get detailed metric-level monitoring
    DETAILED_MONITORING_ENABLED = True
    
    def __init__(self):
        """
        Initialize performance logger - no filepath binding.
        """
        # Data storage - memory only, time metrics only
        self.metrics = {}
        self.metadata = {}
        
        # Thread safety
        self._lock = threading.Lock()
        
        # Initialize with basic metadata
        self.metadata.update({
            "start_timestamp": datetime.now().isoformat(),
            "monitoring_mode": "unified_metric_level"
        })
        
    def record_metric(self, key: str, value: float, stage: str = "unknown"):
        """
        Record a performance metric with enhanced task evaluation handling
        """
        with self._lock:
            # Only record timing metrics
            if self._is_timing_metric(key):
                # Special handling for task_evaluation metrics
                if key.startswith("task_evaluation."):
                    self._process_task_evaluation_metric(key, value)
                else:
                    self.metrics[key] = value
    
    def _process_task_evaluation_metric(self, key: str, value: float):
        """
        Process task_evaluation metrics with unified monitoring for all tasks
        
        All tasks: keep detailed metric-level timings
        """
        # Store all task_evaluation metrics as-is (metric-level monitoring)
        self.metrics[key] = value
        
        # Update aggregated statistics for analysis
        if "evaluation_execution" in key:
            # Accumulate evaluation time
            summary_key = "task_evaluation.aggregated.evaluation_execution_time"
            if summary_key not in self.metrics:
                self.metrics[summary_key] = 0
            self.metrics[summary_key] += value
            
            # Track task count for aggregated statistics
            task_count_key = "task_evaluation.aggregated.task_count"
            if task_count_key not in self.metrics:
                self.metrics[task_count_key] = 0
            self.metrics[task_count_key] += 1
            
        elif "metric_" in key and "execution" in key:
            # Track metric execution times for aggregated stats
            metric_sum_key = "task_evaluation.aggregated.total_metric_time"
            metric_count_key = "task_evaluation.aggregated.metric_operation_count"
            
            if metric_sum_key not in self.metrics:
                self.metrics[metric_sum_key] = 0
            if metric_count_key not in self.metrics:
                self.metrics[metric_count_key] = 0
                
            self.metrics[metric_sum_key] += value
            self.metrics[metric_count_key] += 1
            
            # Calculate average metric time
            if self.metrics[metric_count_key] > 0:
                self.metrics["task_evaluation.aggregated.average_metric_time"] = \
                    self.metrics[metric_sum_key] / self.metrics[metric_count_key]
    
    def _extract_io_operation_type(self, key: str) -> str:
        """
        Extract IO operation type from metric key for categorization
        """
        # Examples:
        # target_worker.bb5e4c0d.evaluation.io.vm_file.http_request.file_transfer -> vm_file
        # target_worker.bb5e4c0d.evaluation.io.chrome_data.browser_state_query -> chrome_data
        parts = key.split(".")
        if ".io." in key:
            io_idx = parts.index("io")
            if io_idx + 1 < len(parts):
                return parts[io_idx + 1]
        return "unknown_io"
    
    def _is_timing_metric(self, key: str) -> bool:
        """Check if metric is a timing metric"""
        timing_keywords = [
            'time', 'duration', 'latency', 'delay', 'execution', 'transfer', 
            'query', 'parse', 'read', 'write', 'processing', 'overhead',
            'coordination', 'aggregation', 'evaluation'
        ]
        key_lower = key.lower()
        return any(keyword in key_lower for keyword in timing_keywords) or key.count('.') >= 2
    
    def update_timing_details(self, details: Dict[str, Any]):
        """
        Update timing details - simplified version without target_worker concept
        """
        with self._lock:
            # Only keep timing-related metrics
            for key, value in details.items():
                if isinstance(value, (int, float)) and self._is_timing_metric(key):
                    if key.startswith("task_evaluation."):
                        self._process_task_evaluation_metric(key, value)
                    else:
                        self.metrics[key] = value

    def update_metadata(self, metadata: Dict[str, Any]):
        """
        Update basic metadata - enhanced for target_worker context
        """
        with self._lock:
            # Only keep timing-related metadata
            timing_metadata = {}
            for k, v in metadata.items():
                if any(keyword in k.lower() for keyword in ['time', 'duration', 'start', 'end', 'batch_id', 'stage', 'worker', 'task']):
                    timing_metadata[k] = v
            self.metadata.update(timing_metadata)
    
    def log_error(self, error_msg: str, context: Optional[Dict[str, Any]] = None):
        """
        Log an error - simplified for time-only mode
        """
        # Skip error logging in time-only mode
        pass
    
    def get_current_data(self) -> Dict[str, Any]:
        """
        Get current performance data structure
        
        Returns:
            Timing data dictionary with metrics and metadata
        """
        with self._lock:
            return {
                "timestamp": datetime.now().isoformat(),
                "stage": self.metadata.get("current_stage", "unknown"),
                "metrics": self.metrics.copy(),
                "metadata": self.metadata.copy()
            }
    
    def write_final_data(self, filepath: str):
        """
        One-time write of final timing data to specified filepath
        """
        # Set end timestamp
        self.metadata["end_timestamp"] = datetime.now().isoformat()
        
        # Get final data
        final_data = self.get_current_data()
        
        # Write performance file (timing only)
        self._write_performance_file(final_data, filepath)
        
        print(f"Performance log written to: {filepath}")
    
    def _write_performance_file(self, data: Dict[str, Any], filepath: str):
        """Write performance data to file."""
        try:
            filepath = Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Failed to write performance file: {e}")
    

    
    @contextmanager
    def stage_context(self, stage_name: str):
        """
        Context manager for tracking different stages.
        
        Args:
            stage_name: Name of the stage (env_preparation/rollout_execution/task_evaluation)
        """
        old_stage = self.metadata.get("current_stage")
        self.metadata["current_stage"] = stage_name
        try:
            yield
        finally:
            if old_stage:
                self.metadata["current_stage"] = old_stage
            else:
                self.metadata.pop("current_stage", None) 

    def merge_data(self, other_metrics: dict):
        """
        Merge performance data from another logger instance.

        This is used to aggregate metrics collected by worker processes
        into the main task manager's logger.

        Args:
            other_metrics (dict): A dictionary of metrics, typically from
                                  another PerformanceLogger's get_current_data().
        """
        if not isinstance(other_metrics, dict):
            return

        with self._lock:
            # Merge the 'metrics' dictionary
            if 'metrics' in other_metrics and isinstance(other_metrics['metrics'], dict):
                self.metrics.update(other_metrics['metrics'])
            
            # Merge the 'metadata' dictionary
            if 'metadata' in other_metrics and isinstance(other_metrics['metadata'], dict):
                self.metadata.update(other_metrics['metadata']) 