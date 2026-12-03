"""
vLLM Compatibility Module for Verl-GUI

This module provides compatibility shims for vLLM version differences,
particularly for model/state_dict access between v0.7.x and v0.10.x.

The main issue addressed:
- vLLM 0.10.0 V1 engine blocks direct model access
- PR #10353 will add get_model() API but isn't merged yet
- This module provides a working solution for V0 engine mode
"""

import os
import logging
from typing import Optional, Dict, Any
import torch.nn as nn

logger = logging.getLogger(__name__)


def detect_vllm_version():
    """Detect vLLM version and engine mode"""
    try:
        import vllm
        version = vllm.__version__
        
        # Check engine mode
        v1_env = os.environ.get("VLLM_USE_V1", "").lower()
        if v1_env in ["0", "false"]:
            engine_mode = "V0"
        else:
            # V1 is default in 0.10.0+
            engine_mode = "V1" if version >= "0.10.0" else "V0"
        
        return {
            "version": version,
            "engine_mode": engine_mode,
            "v1_available": version >= "0.10.0"
        }
    except ImportError:
        return None


def get_model_from_llm(llm) -> Optional[nn.Module]:
    """
    Extract model from vLLM LLM instance with version compatibility.
    
    This function handles multiple vLLM versions and engine modes:
    - vLLM 0.7.x: Direct access via model_executor path
    - vLLM 0.10.0 V0 mode: Same as 0.7.x
    - vLLM 0.10.0 V1 mode: Not supported (requires PR #10353)
    
    Args:
        llm: vLLM LLM instance
        
    Returns:
        nn.Module if successful, None otherwise
        
    Raises:
        RuntimeError: If V1 engine is detected without get_model() support
    """
    # First check if native get_model() exists (PR #10353 merged)
    if hasattr(llm.llm_engine, 'get_model') and callable(llm.llm_engine.get_model):
        logger.info("Using native get_model() API")
        try:
            return llm.llm_engine.get_model()
        except Exception as e:
            logger.warning(f"Native get_model() failed: {e}")
    
    # Check if V0 engine path is available
    if hasattr(llm.llm_engine, 'model_executor'):
        logger.info("Using V0 engine model access path")
        try:
            # Navigate the V0 structure
            executor = llm.llm_engine.model_executor
            
            # Handle different structures
            if hasattr(executor, 'driver_worker'):
                driver = executor.driver_worker
                
                # Check for worker attribute
                if hasattr(driver, 'worker'):
                    worker = driver.worker
                else:
                    worker = driver
                
                # Get model from model_runner
                if hasattr(worker, 'model_runner'):
                    if hasattr(worker.model_runner, 'model'):
                        return worker.model_runner.model
                    
            # Alternative path for some configurations
            if hasattr(executor, 'workers'):
                if len(executor.workers) > 0:
                    worker = executor.workers[0]
                    if hasattr(worker, 'model_runner'):
                        if hasattr(worker.model_runner, 'model'):
                            return worker.model_runner.model
                            
        except Exception as e:
            logger.error(f"Failed to access model via V0 path: {e}")
    
    # V1 engine without get_model() - not supported
    if not hasattr(llm.llm_engine, 'model_executor'):
        raise RuntimeError(
            "vLLM V1 engine detected without model access support. "
            "Options:\n"
            "1. Set VLLM_USE_V1=0 to use V0 engine\n"
            "2. Wait for PR #10353 to be merged\n"
            "3. Use vLLM < 0.10.0"
        )
    
    return None


def get_state_dict_from_llm(llm) -> Optional[Dict[str, Any]]:
    """
    Extract state_dict from vLLM LLM instance.
    
    Args:
        llm: vLLM LLM instance
        
    Returns:
        State dict if successful, None otherwise
    """
    try:
        model = get_model_from_llm(llm)
        if model is not None:
            return model.state_dict()
    except Exception as e:
        logger.error(f"Failed to get state_dict: {e}")
    
    return None


def monkey_patch_get_model(llm):
    """
    Monkey-patch get_model() method onto vLLM LLMEngine for V0 compatibility.
    
    This adds a get_model() method that mimics what PR #10353 would provide,
    allowing code to be written for the future API while working today.
    
    Args:
        llm: vLLM LLM instance to patch
        
    Example:
        >>> from vllm import LLM
        >>> llm = LLM(model="facebook/opt-125m")
        >>> monkey_patch_get_model(llm)
        >>> model = llm.llm_engine.get_model()  # Now works!
    """
    import types
    
    if hasattr(llm.llm_engine, 'get_model'):
        logger.info("get_model() already exists, skipping monkey-patch")
        return
    
    def _get_model(self) -> nn.Module:
        """Get the underlying model (monkey-patched implementation)"""
        if hasattr(self, 'model_executor'):
            executor = self.model_executor
            if hasattr(executor, 'driver_worker'):
                driver = executor.driver_worker
                worker = driver.worker if hasattr(driver, 'worker') else driver
                if hasattr(worker, 'model_runner') and hasattr(worker.model_runner, 'model'):
                    return worker.model_runner.model
        raise AttributeError("Cannot access model - V0 engine structure not found")
    
    # Apply monkey-patch
    llm.llm_engine.get_model = types.MethodType(_get_model, llm.llm_engine)
    logger.info("Successfully monkey-patched get_model() method")


def ensure_v0_compatibility():
    """
    Ensure V0 engine mode is enabled for compatibility.
    
    This should be called before importing vLLM or creating LLM instances.
    """
    current = os.environ.get("VLLM_USE_V1", "")
    if current != "0":
        os.environ["VLLM_USE_V1"] = "0"
        logger.info("Set VLLM_USE_V1=0 for V0 engine compatibility")
        return True
    return False


class VLLMCompatibilityWrapper:
    """
    Wrapper class that provides consistent model access across vLLM versions.
    
    Example:
        >>> from vllm import LLM
        >>> from verl.utils.vllm_compat import VLLMCompatibilityWrapper
        >>> 
        >>> llm = LLM(model="facebook/opt-125m")
        >>> wrapper = VLLMCompatibilityWrapper(llm)
        >>> 
        >>> # Works regardless of vLLM version or engine mode
        >>> model = wrapper.get_model()
        >>> state_dict = wrapper.get_state_dict()
    """
    
    def __init__(self, llm):
        self.llm = llm
        self.version_info = detect_vllm_version()
        
        # Apply monkey-patch if needed
        if self.version_info and self.version_info["engine_mode"] == "V0":
            monkey_patch_get_model(llm)
    
    def get_model(self) -> nn.Module:
        """Get the underlying model with version compatibility"""
        model = get_model_from_llm(self.llm)
        if model is None:
            raise RuntimeError("Failed to access model from vLLM")
        return model
    
    def get_state_dict(self) -> Dict[str, Any]:
        """Get model state dict with version compatibility"""
        state_dict = get_state_dict_from_llm(self.llm)
        if state_dict is None:
            raise RuntimeError("Failed to get state_dict from vLLM")
        return state_dict
    
    def load_weights(self, weights: Dict[str, Any]):
        """Load weights into the model"""
        model = self.get_model()
        
        # Handle iterator of tensors (vLLM style)
        if hasattr(model, 'load_weights'):
            model.load_weights(weights.values())
        else:
            # Standard PyTorch style
            model.load_state_dict(weights)
    
    @property
    def is_v1_engine(self) -> bool:
        """Check if running with V1 engine"""
        return self.version_info and self.version_info["engine_mode"] == "V1"
    
    @property
    def has_native_get_model(self) -> bool:
        """Check if native get_model() is available"""
        return hasattr(self.llm.llm_engine, 'get_model')


# Convenience function for quick setup
def setup_vllm_compatibility():
    """
    One-line setup for vLLM compatibility.
    
    Call this before creating vLLM instances:
        >>> from verl.utils.vllm_compat import setup_vllm_compatibility
        >>> setup_vllm_compatibility()
        >>> # Now create vLLM instances with V0 compatibility
    """
    ensure_v0_compatibility()
    logger.info("vLLM compatibility mode enabled")