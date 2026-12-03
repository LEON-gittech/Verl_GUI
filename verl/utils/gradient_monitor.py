# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Gradient monitoring utilities for debugging training issues
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from collections import defaultdict
import logging
import json
import os
from datetime import datetime

logger = logging.getLogger(__name__)


class GradientMonitor:
    """
    Comprehensive gradient monitoring for debugging training issues
    """
    
    def __init__(
        self, 
        module: nn.Module,
        save_dir: str = "gradient_analysis",
        enable_detailed_analysis: bool = True,
        anomaly_threshold: float = 100.0,
        track_top_k_params: int = 20,
        verbose: bool = True
    ):
        """
        Args:
            module: The model to monitor
            save_dir: Directory to save gradient analysis
            enable_detailed_analysis: Whether to perform per-layer analysis
            anomaly_threshold: Threshold for detecting gradient anomalies
            track_top_k_params: Number of top parameters to track
            verbose: Whether to print detailed logs
        """
        self.module = module
        self.save_dir = save_dir
        self.enable_detailed_analysis = enable_detailed_analysis
        self.anomaly_threshold = anomaly_threshold
        self.track_top_k_params = track_top_k_params
        self.verbose = verbose
        self.step_count = 0
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # History tracking
        self.gradient_history = defaultdict(list)
        self.anomaly_history = []
        
    def analyze_gradients(
        self, 
        loss: torch.Tensor,
        step: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Analyze gradients after backward pass
        
        Args:
            loss: The loss tensor (for reference)
            step: Current training step
            metadata: Additional metadata to log
            
        Returns:
            Dictionary containing gradient analysis
        """
        if step is None:
            step = self.step_count
            self.step_count += 1
            
        analysis = {
            "step": step,
            "loss": loss.item() if hasattr(loss, 'item') else float(loss),
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        
        # Collect gradient statistics
        grad_stats = self._compute_gradient_statistics()
        analysis["gradient_stats"] = grad_stats
        
        # Detect anomalies
        anomalies = self._detect_anomalies(grad_stats)
        analysis["anomalies"] = anomalies
        
        # Per-layer analysis
        if self.enable_detailed_analysis:
            layer_analysis = self._analyze_per_layer()
            analysis["layer_analysis"] = layer_analysis
            
            # Find parameters with largest gradients
            top_params = self._find_top_gradient_params()
            analysis["top_gradient_params"] = top_params
        
        # Check for gradient explosion/vanishing
        gradient_health = self._check_gradient_health(grad_stats)
        analysis["gradient_health"] = gradient_health
        
        # Update history
        self._update_history(analysis)
        
        # Log warnings if needed
        if anomalies or gradient_health["status"] != "healthy":
            self._log_warnings(analysis)
            
        # Save analysis if anomaly detected
        if anomalies or (step % 100 == 0):  # Save every 100 steps or on anomaly
            self._save_analysis(analysis, step)
            
        return analysis
    
    def _compute_gradient_statistics(self) -> Dict[str, float]:
        """Compute overall gradient statistics"""
        param_count = 0
        zero_grad_count = 0
        
        # Compute statistics incrementally without concatenating all gradients
        total_norm_sq = 0.0
        sum_abs = 0.0
        sum_sq = 0.0
        max_abs = 0.0
        min_abs = float('inf')
        total_elements = 0
        
        # For percentiles, we'll sample gradients instead of using all
        sampled_grads = []
        max_samples = 100000  # Limit samples for percentile calculation
        
        for name, param in self.module.named_parameters():
            if param.grad is not None:
                grad_data = param.grad.data
                param_count += 1
                
                # Check for zero gradients
                if torch.all(grad_data == 0):
                    zero_grad_count += 1
                
                # Flatten gradient
                grad_flat = grad_data.view(-1)
                
                # Ensure float dtype
                if grad_flat.dtype not in [torch.float32, torch.float64]:
                    grad_flat = grad_flat.float()
                
                # Update statistics
                total_norm_sq += torch.norm(grad_flat, p=2).item() ** 2
                abs_grad = torch.abs(grad_flat)
                sum_abs += torch.sum(abs_grad).item()
                sum_sq += torch.sum(grad_flat ** 2).item()
                max_abs = max(max_abs, torch.max(abs_grad).item())
                
                non_zero_grads = abs_grad[abs_grad > 0]
                if len(non_zero_grads) > 0:
                    min_abs = min(min_abs, torch.min(non_zero_grads).item())
                
                total_elements += grad_flat.numel()
                
                # Sample gradients for percentile calculation
                if len(sampled_grads) < max_samples:
                    # Take a subset if gradient is too large
                    if grad_flat.numel() > 10000:
                        # Random sample
                        indices = torch.randperm(grad_flat.numel())[:1000]
                        sampled_grads.append(abs_grad[indices])
                    else:
                        sampled_grads.append(abs_grad)
                    
        if param_count == 0:
            return {
                "total_norm": 0.0,
                "mean_norm": 0.0,
                "max_norm": 0.0,
                "min_norm": 0.0,
                "param_count": 0,
                "zero_grad_count": 0
            }
        
        # Compute final statistics
        total_norm = float(np.sqrt(total_norm_sq))
        mean_norm = sum_abs / total_elements if total_elements > 0 else 0.0
        
        if min_abs == float('inf'):
            min_abs = 0.0
        
        # Compute standard deviation
        mean = sum_abs / total_elements if total_elements > 0 else 0.0
        variance = (sum_sq / total_elements - mean ** 2) if total_elements > 0 else 0.0
        std = float(np.sqrt(max(0, variance)))  # Ensure non-negative
        
        # Compute percentiles from sampled gradients
        percentiles = {"percentile_25": 0.0, "percentile_50": 0.0, 
                      "percentile_75": 0.0, "percentile_95": 0.0, "percentile_99": 0.0}
        
        if sampled_grads:
            sampled_tensor = torch.cat(sampled_grads)
            if len(sampled_tensor) > 0:
                # Ensure reasonable size for quantile computation
                if len(sampled_tensor) > max_samples:
                    # Further subsample if needed
                    indices = torch.randperm(len(sampled_tensor))[:max_samples]
                    sampled_tensor = sampled_tensor[indices]
                
                quantiles = torch.quantile(
                    sampled_tensor,
                    torch.tensor([0.25, 0.5, 0.75, 0.95, 0.99], 
                               dtype=sampled_tensor.dtype, 
                               device=sampled_tensor.device)
                )
                percentiles = {
                    "percentile_25": quantiles[0].item(),
                    "percentile_50": quantiles[1].item(),
                    "percentile_75": quantiles[2].item(),
                    "percentile_95": quantiles[3].item(),
                    "percentile_99": quantiles[4].item(),
                }
        
        return {
            "total_norm": total_norm,
            "mean_norm": mean_norm,
            "max_norm": max_abs,
            "min_norm": min_abs,
            "std": std,
            "param_count": param_count,
            "zero_grad_count": zero_grad_count,
            **percentiles
        }
    
    def _detect_anomalies(self, grad_stats: Dict[str, float]) -> List[str]:
        """Detect gradient anomalies"""
        anomalies = []
        
        # Check for gradient explosion
        if grad_stats["total_norm"] > self.anomaly_threshold:
            anomalies.append(f"Gradient explosion detected: norm={grad_stats['total_norm']:.4f}")
            
        # Check for gradient vanishing
        if grad_stats["mean_norm"] < 1e-8 and grad_stats["param_count"] > 0:
            anomalies.append(f"Gradient vanishing detected: mean_norm={grad_stats['mean_norm']:.2e}")
            
        # Check for NaN/Inf
        for name, param in self.module.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    anomalies.append(f"NaN gradient detected in {name}")
                if torch.isinf(param.grad).any():
                    anomalies.append(f"Inf gradient detected in {name}")
                    
        # Check for too many zero gradients
        if grad_stats["param_count"] > 0:
            zero_ratio = grad_stats["zero_grad_count"] / grad_stats["param_count"]
            if zero_ratio > 0.5:
                anomalies.append(f"High zero gradient ratio: {zero_ratio:.2%}")
                
        return anomalies
    
    def _analyze_per_layer(self) -> Dict[str, Dict[str, float]]:
        """Analyze gradients per layer"""
        layer_stats = {}
        
        # Group parameters by layer and compute stats incrementally
        layer_info = defaultdict(lambda: {
            "norm_sq": 0.0,
            "sum_abs": 0.0,
            "max_abs": 0.0,
            "total_elements": 0,
            "param_count": 0,
            "param_names": []
        })
        
        for name, param in self.module.named_parameters():
            if param.grad is not None:
                # Extract layer name
                parts = name.split('.')
                if len(parts) >= 3 and 'layers' in name:
                    layer_name = '.'.join(parts[:3])
                else:
                    layer_name = parts[0] if parts else 'unknown'
                
                grad_data = param.grad.data.view(-1)
                
                # Ensure float dtype
                if grad_data.dtype not in [torch.float32, torch.float64]:
                    grad_data = grad_data.float()
                
                # Update layer statistics
                info = layer_info[layer_name]
                info["norm_sq"] += torch.norm(grad_data, p=2).item() ** 2
                info["sum_abs"] += torch.sum(torch.abs(grad_data)).item()
                info["max_abs"] = max(info["max_abs"], torch.max(torch.abs(grad_data)).item())
                info["total_elements"] += grad_data.numel()
                info["param_count"] += 1
                info["param_names"].append(name)
        
        # Compute final statistics for each layer
        for layer_name, info in layer_info.items():
            if info["total_elements"] > 0:
                layer_stats[layer_name] = {
                    "norm": float(np.sqrt(info["norm_sq"])),
                    "mean": info["sum_abs"] / info["total_elements"],
                    "max": info["max_abs"],
                    "param_count": info["param_count"]
                }
                
        return layer_stats
    
    def _find_top_gradient_params(self) -> List[Dict[str, Any]]:
        """Find parameters with largest gradient norms"""
        param_norms = []
        
        for name, param in self.module.named_parameters():
            if param.grad is not None:
                grad_norm = torch.norm(param.grad.data, p=2).item()
                param_norms.append({
                    "name": name,
                    "grad_norm": grad_norm,
                    "shape": list(param.shape),
                    "num_elements": param.numel(),
                    "mean_grad": torch.mean(torch.abs(param.grad.data)).item(),
                    "max_grad": torch.max(torch.abs(param.grad.data)).item(),
                })
                
        # Sort by gradient norm
        param_norms.sort(key=lambda x: x["grad_norm"], reverse=True)
        
        return param_norms[:self.track_top_k_params]
    
    def _check_gradient_health(self, grad_stats: Dict[str, float]) -> Dict[str, Any]:
        """Check overall gradient health"""
        status = "healthy"
        issues = []
        
        # Check for explosion
        if grad_stats["total_norm"] > self.anomaly_threshold:
            status = "exploding"
            issues.append(f"Gradient norm too high: {grad_stats['total_norm']:.4f}")
            
        # Check for vanishing
        elif grad_stats["mean_norm"] < 1e-7:
            status = "vanishing"
            issues.append(f"Gradient norm too low: {grad_stats['mean_norm']:.2e}")
            
        # Check distribution
        if grad_stats["param_count"] > 0:
            # Check if gradients are too concentrated
            if grad_stats["percentile_99"] / (grad_stats["percentile_50"] + 1e-8) > 1000:
                issues.append("Gradient distribution highly skewed")
                
        return {
            "status": status,
            "issues": issues,
            "recommendation": self._get_recommendation(status, grad_stats)
        }
    
    def _get_recommendation(self, status: str, grad_stats: Dict[str, float]) -> str:
        """Get recommendation based on gradient health"""
        if status == "exploding":
            return "Consider reducing learning rate or increasing gradient clipping threshold"
        elif status == "vanishing":
            return "Consider increasing learning rate or checking model architecture"
        elif grad_stats["zero_grad_count"] > grad_stats["param_count"] * 0.3:
            return "Many parameters have zero gradients - check if model is properly connected"
        else:
            return "Gradients appear healthy"
    
    def _update_history(self, analysis: Dict[str, Any]):
        """Update gradient history"""
        self.gradient_history["total_norm"].append(analysis["gradient_stats"]["total_norm"])
        self.gradient_history["mean_norm"].append(analysis["gradient_stats"]["mean_norm"])
        self.gradient_history["loss"].append(analysis["loss"])
        
        if analysis["anomalies"]:
            self.anomaly_history.append({
                "step": analysis["step"],
                "anomalies": analysis["anomalies"]
            })
            
    def _log_warnings(self, analysis: Dict[str, Any]):
        """Log warnings for anomalies"""
        if self.verbose:
            print("\n" + "="*80)
            print(f"⚠️  GRADIENT ANOMALY DETECTED at step {analysis['step']}")
            print("="*80)
            
            if analysis["anomalies"]:
                print("Anomalies:")
                for anomaly in analysis["anomalies"]:
                    print(f"  - {anomaly}")
                    
            print(f"\nGradient Statistics:")
            for key, value in analysis["gradient_stats"].items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.6f}")
                else:
                    print(f"  {key}: {value}")
                    
            if "gradient_health" in analysis:
                print(f"\nHealth Status: {analysis['gradient_health']['status']}")
                print(f"Recommendation: {analysis['gradient_health']['recommendation']}")
                
            print("="*80 + "\n")
            
    def _save_analysis(self, analysis: Dict[str, Any], step: int):
        """Save gradient analysis to file"""
        filename = os.path.join(self.save_dir, f"gradient_analysis_step_{step}.json")
        
        # Convert tensors to lists for JSON serialization
        def convert_to_serializable(obj):
            if isinstance(obj, torch.Tensor):
                return obj.tolist()
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            else:
                return obj
                
        serializable_analysis = convert_to_serializable(analysis)
        
        with open(filename, 'w') as f:
            json.dump(serializable_analysis, f, indent=2)
            
        if self.verbose:
            logger.info(f"Gradient analysis saved to {filename}")
            
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of gradient monitoring"""
        if not self.gradient_history["total_norm"]:
            return {"message": "No gradient data collected yet"}
            
        return {
            "total_steps": len(self.gradient_history["total_norm"]),
            "anomaly_count": len(self.anomaly_history),
            "avg_grad_norm": np.mean(self.gradient_history["total_norm"]),
            "max_grad_norm": np.max(self.gradient_history["total_norm"]),
            "min_grad_norm": np.min(self.gradient_history["total_norm"]),
            "recent_anomalies": self.anomaly_history[-5:] if self.anomaly_history else []
        }


def monitor_gradient_during_training(
    module: nn.Module,
    loss: torch.Tensor,
    step: int,
    role: str = "actor",
    save_dir: str = "gradient_analysis",
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Convenience function to monitor gradients during training
    
    Args:
        module: The model being trained
        loss: The loss tensor
        step: Current training step
        role: Role of the model (actor/critic)
        save_dir: Directory to save analysis
        verbose: Whether to print detailed logs
        
    Returns:
        Gradient analysis dictionary
    """
    monitor = GradientMonitor(
        module=module,
        save_dir=os.path.join(save_dir, role),
        enable_detailed_analysis=True,
        anomaly_threshold=100.0,
        verbose=verbose
    )
    
    return monitor.analyze_gradients(loss, step)