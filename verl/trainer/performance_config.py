"""
Configuration classes for performance monitoring system.
Provides essential configuration options for rollout performance monitoring.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class PerformanceMonitoringConfig:
    """
    Minimal performance monitoring configuration
    Only essential settings for enabling monitoring and output location
    """
    
    enabled: bool = False
    """Whether performance monitoring is enabled globally."""
    
    output_dir: Optional[str] = None
    """Custom output directory for performance logs. If None, uses timer_results in project root.""" 