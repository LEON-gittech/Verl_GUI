#!/usr/bin/env python3
"""
Test script to explore methods for accessing model/state_dict in vLLM 0.10.0
Handles both V0 and V1 engine architectures.

Usage:
    # Test with V1 engine (default in 0.10.0)
    python test_vllm_model_access.py
    
    # Test with V0 engine
    VLLM_USE_V1=0 python test_vllm_model_access.py
    
    # Test with specific model
    python test_vllm_model_access.py --model gpt2
    
    # Verbose output
    python test_vllm_model_access.py --verbose
"""

import os
import sys
import json
import argparse
import traceback
from typing import Dict, Any, Optional, List, Tuple
import inspect
from datetime import datetime

# Color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_header(text: str):
    """Print a formatted header"""
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.BLUE}{text}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.ENDC}")


def print_success(method: str, message: str):
    """Print success message"""
    print(f"{Colors.GREEN}✓ {method}: {message}{Colors.ENDC}")


def print_failure(method: str, error: str):
    """Print failure message"""
    print(f"{Colors.RED}✗ {method}: {error}{Colors.ENDC}")


def print_info(message: str):
    """Print info message"""
    print(f"{Colors.CYAN}ℹ {message}{Colors.ENDC}")


def print_warning(message: str):
    """Print warning message"""
    print(f"{Colors.YELLOW}⚠ {message}{Colors.ENDC}")


class VLLMModelAccessTester:
    """Test various methods to access model/state_dict in vLLM"""
    
    def __init__(self, model_name: str = "facebook/opt-125m", verbose: bool = False):
        self.model_name = model_name
        self.verbose = verbose
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "model": model_name,
            "vllm_version": None,
            "engine_mode": None,
            "methods": {},
            "successful_methods": [],
            "failed_methods": [],
            "recommendations": []
        }
        self.llm = None
        
    def setup(self):
        """Initialize vLLM and detect configuration"""
        print_header("Setting up vLLM")
        
        try:
            import torch
            import vllm
            from vllm import LLM
            
            # Detect versions
            self.results["vllm_version"] = vllm.__version__
            self.results["torch_version"] = torch.__version__
            self.results["cuda_available"] = torch.cuda.is_available()
            
            # Detect engine mode
            v1_mode = os.environ.get("VLLM_USE_V1", "").lower()
            if v1_mode == "0" or v1_mode == "false":
                self.results["engine_mode"] = "V0"
            else:
                # V1 is default in 0.10.0
                self.results["engine_mode"] = "V1"
            
            print_info(f"vLLM version: {self.results['vllm_version']}")
            print_info(f"PyTorch version: {self.results['torch_version']}")
            print_info(f"CUDA available: {self.results['cuda_available']}")
            print_info(f"Engine mode: {self.results['engine_mode']}")
            
            # Initialize LLM
            print_info(f"Initializing LLM with model: {self.model_name}")
            
            # Use minimal configuration for testing
            init_kwargs = {
                "model": self.model_name,
                "trust_remote_code": True,
                "max_model_len": 512,  # Small for testing
                "gpu_memory_utilization": 0.2,  # Minimal GPU usage
            }
            
            # Add external_launcher for Verl-GUI compatibility
            if self.results["engine_mode"] == "V0":
                init_kwargs["distributed_executor_backend"] = "external_launcher"
                init_kwargs["seed"] = 42  # Required for external_launcher backend
            
            self.llm = LLM(**init_kwargs)
            print_success("Setup", "vLLM initialized successfully")
            return True
            
        except Exception as e:
            print_failure("Setup", str(e))
            if self.verbose:
                traceback.print_exc()
            return False
    
    def explore_attributes(self, obj, prefix: str = "", max_depth: int = 3, depth: int = 0) -> Dict[str, Any]:
        """Recursively explore object attributes"""
        if depth >= max_depth:
            return {}
        
        attributes = {}
        try:
            for attr_name in dir(obj):
                if attr_name.startswith('__'):
                    continue
                    
                full_name = f"{prefix}.{attr_name}" if prefix else attr_name
                
                try:
                    attr_value = getattr(obj, attr_name)
                    attr_type = type(attr_value).__name__
                    
                    # Look for interesting attributes
                    if any(keyword in attr_name.lower() for keyword in ['model', 'weight', 'state', 'param', 'engine', 'worker', 'runner', 'executor']):
                        attributes[full_name] = {
                            "type": attr_type,
                            "value": str(attr_value)[:100] if not callable(attr_value) else "callable"
                        }
                        
                        # Recursively explore promising objects
                        if not callable(attr_value) and attr_type not in ['str', 'int', 'float', 'bool', 'NoneType']:
                            sub_attrs = self.explore_attributes(attr_value, full_name, max_depth, depth + 1)
                            attributes.update(sub_attrs)
                            
                except Exception:
                    pass
                    
        except Exception:
            pass
            
        return attributes
    
    def test_method_1_classic_v0_path(self):
        """Test classic V0 engine path"""
        method = "Classic V0 Path"
        print_header(f"Testing Method 1: {method}")
        
        try:
            model = (self.llm.llm_engine
                    .model_executor.driver_worker.worker
                    .model_runner.model)
            
            # Try to get state_dict
            state_dict = model.state_dict()
            
            print_success(method, f"Successfully accessed model with {len(state_dict)} parameters")
            self.results["methods"][method] = {
                "success": True,
                "path": "llm.llm_engine.model_executor.driver_worker.worker.model_runner.model",
                "param_count": len(state_dict)
            }
            self.results["successful_methods"].append(method)
            return True
            
        except AttributeError as e:
            print_failure(method, f"AttributeError: {e}")
            self.results["methods"][method] = {
                "success": False,
                "error": str(e)
            }
            self.results["failed_methods"].append(method)
            return False
        except Exception as e:
            print_failure(method, f"Unexpected error: {e}")
            self.results["methods"][method] = {
                "success": False,
                "error": str(e)
            }
            self.results["failed_methods"].append(method)
            return False
    
    def test_method_2_attribute_exploration(self):
        """Explore all attributes to find model references"""
        method = "Attribute Exploration"
        print_header(f"Testing Method 2: {method}")
        
        try:
            attributes = self.explore_attributes(self.llm.llm_engine)
            
            model_attrs = {k: v for k, v in attributes.items() if 'model' in k.lower()}
            
            if self.verbose:
                print_info(f"Found {len(attributes)} total attributes")
                print_info(f"Found {len(model_attrs)} model-related attributes:")
                for attr, info in list(model_attrs.items())[:10]:
                    print(f"  - {attr}: {info['type']}")
            
            # Try to find actual model instances
            successful_paths = []
            for attr_path in model_attrs.keys():
                try:
                    # Navigate to the attribute
                    obj = self.llm.llm_engine
                    for part in attr_path.split('.')[1:]:  # Skip first part (llm_engine)
                        obj = getattr(obj, part)
                    
                    # Check if it has state_dict method
                    if hasattr(obj, 'state_dict') and callable(obj.state_dict):
                        state_dict = obj.state_dict()
                        if len(state_dict) > 0:
                            successful_paths.append((attr_path, len(state_dict)))
                            print_success(method, f"Found model at: {attr_path} ({len(state_dict)} params)")
                except:
                    continue
            
            if successful_paths:
                self.results["methods"][method] = {
                    "success": True,
                    "paths": successful_paths
                }
                self.results["successful_methods"].append(method)
                return True
            else:
                print_warning(f"{method}: Found {len(model_attrs)} model attributes but none with accessible state_dict")
                self.results["methods"][method] = {
                    "success": False,
                    "model_attributes_found": len(model_attrs)
                }
                self.results["failed_methods"].append(method)
                return False
                
        except Exception as e:
            print_failure(method, str(e))
            self.results["methods"][method] = {
                "success": False,
                "error": str(e)
            }
            self.results["failed_methods"].append(method)
            return False
    
    def test_method_3_private_attributes(self):
        """Check private/internal attributes"""
        method = "Private Attributes"
        print_header(f"Testing Method 3: {method}")
        
        private_attrs_to_check = [
            '_model',
            '_engine',
            '_core',
            '_model_runner',
            '_executor',
            '_worker',
            '_workers'
        ]
        
        found_attrs = []
        
        try:
            # Check LLM object
            for attr in private_attrs_to_check:
                if hasattr(self.llm, attr):
                    found_attrs.append(f"llm.{attr}")
                    
            # Check llm_engine
            for attr in private_attrs_to_check:
                if hasattr(self.llm.llm_engine, attr):
                    found_attrs.append(f"llm.llm_engine.{attr}")
            
            if found_attrs:
                print_info(f"Found private attributes: {found_attrs}")
                
                # Try to access model through these
                for attr_path in found_attrs:
                    try:
                        obj = self.llm
                        for part in attr_path.split('.')[1:]:
                            obj = getattr(obj, part)
                        
                        if hasattr(obj, 'state_dict'):
                            state_dict = obj.state_dict()
                            print_success(method, f"Found model via {attr_path} ({len(state_dict)} params)")
                            self.results["methods"][method] = {
                                "success": True,
                                "path": attr_path,
                                "param_count": len(state_dict)
                            }
                            self.results["successful_methods"].append(method)
                            return True
                    except:
                        continue
            
            print_warning(f"{method}: Found {len(found_attrs)} private attributes but no accessible model")
            self.results["methods"][method] = {
                "success": False,
                "private_attrs_found": found_attrs
            }
            self.results["failed_methods"].append(method)
            return False
            
        except Exception as e:
            print_failure(method, str(e))
            self.results["methods"][method] = {
                "success": False,
                "error": str(e)
            }
            self.results["failed_methods"].append(method)
            return False
    
    def test_method_4_worker_array(self):
        """Try accessing through worker array"""
        method = "Worker Array Access"
        print_header(f"Testing Method 4: {method}")
        
        paths_to_try = [
            "llm.llm_engine.workers",
            "llm.llm_engine._workers",
            "llm.llm_engine.model_executor.workers" if hasattr(self.llm.llm_engine, 'model_executor') else None,
        ]
        
        for path in paths_to_try:
            if not path:
                continue
                
            try:
                # Navigate to workers
                obj = self.llm
                for part in path.split('.')[1:]:
                    obj = getattr(obj, part)
                
                if hasattr(obj, '__len__') and len(obj) > 0:
                    # Try first worker
                    worker = obj[0]
                    
                    # Try different paths within worker
                    worker_paths = [
                        'model',
                        'model_runner.model',
                        'worker.model',
                        'worker.model_runner.model'
                    ]
                    
                    for worker_path in worker_paths:
                        try:
                            model = worker
                            for part in worker_path.split('.'):
                                model = getattr(model, part)
                            
                            if hasattr(model, 'state_dict'):
                                state_dict = model.state_dict()
                                full_path = f"{path}[0].{worker_path}"
                                print_success(method, f"Found model at {full_path} ({len(state_dict)} params)")
                                self.results["methods"][method] = {
                                    "success": True,
                                    "path": full_path,
                                    "param_count": len(state_dict)
                                }
                                self.results["successful_methods"].append(method)
                                return True
                        except:
                            continue
                            
            except AttributeError:
                continue
            except Exception:
                continue
        
        print_failure(method, "No accessible workers found")
        self.results["methods"][method] = {
            "success": False,
            "error": "No worker array access available"
        }
        self.results["failed_methods"].append(method)
        return False
    
    def test_method_5_engine_core(self):
        """Explore EngineCore for V1 engine"""
        method = "EngineCore Exploration (V1)"
        print_header(f"Testing Method 5: {method}")
        
        if self.results["engine_mode"] != "V1":
            print_info(f"{method}: Skipping - not in V1 mode")
            return False
        
        try:
            # Check for EngineCore
            if hasattr(self.llm.llm_engine, 'engine_core'):
                print_info("Found engine_core attribute")
                
                # Explore EngineCore
                core_attrs = self.explore_attributes(self.llm.llm_engine.engine_core, "engine_core")
                
                if self.verbose:
                    print_info(f"EngineCore attributes: {list(core_attrs.keys())[:10]}")
                
                # Look for model in EngineCore
                for attr_path, info in core_attrs.items():
                    if 'model' in attr_path.lower():
                        print_info(f"Found: {attr_path} ({info['type']})")
                
                self.results["methods"][method] = {
                    "success": False,
                    "note": "EngineCore found but no direct model access",
                    "core_attrs": len(core_attrs)
                }
                self.results["failed_methods"].append(method)
                return False
            else:
                print_warning(f"{method}: No engine_core attribute found")
                self.results["methods"][method] = {
                    "success": False,
                    "error": "No engine_core attribute"
                }
                self.results["failed_methods"].append(method)
                return False
                
        except Exception as e:
            print_failure(method, str(e))
            self.results["methods"][method] = {
                "success": False,
                "error": str(e)
            }
            self.results["failed_methods"].append(method)
            return False
    
    def test_method_6_runtime_api(self):
        """Test runtime weight update API methods"""
        method = "Runtime Weight API"
        print_header(f"Testing Method 6: {method}")
        
        try:
            # Check for weight-related methods
            weight_methods = []
            for attr_name in dir(self.llm.llm_engine):
                if 'weight' in attr_name.lower() or 'load' in attr_name.lower():
                    weight_methods.append(attr_name)
            
            if weight_methods:
                print_info(f"Found weight-related methods: {weight_methods}")
                
                # Check if there's a get_model or similar
                if hasattr(self.llm.llm_engine, 'get_model'):
                    model = self.llm.llm_engine.get_model()
                    state_dict = model.state_dict()
                    print_success(method, f"Found get_model() method ({len(state_dict)} params)")
                    self.results["methods"][method] = {
                        "success": True,
                        "path": "llm.llm_engine.get_model()",
                        "param_count": len(state_dict)
                    }
                    self.results["successful_methods"].append(method)
                    return True
            
            print_warning(f"{method}: Found {len(weight_methods)} weight methods but no get_model()")
            self.results["methods"][method] = {
                "success": False,
                "weight_methods_found": weight_methods
            }
            self.results["failed_methods"].append(method)
            return False
            
        except Exception as e:
            print_failure(method, str(e))
            self.results["methods"][method] = {
                "success": False,
                "error": str(e)
            }
            self.results["failed_methods"].append(method)
            return False
    
    def test_method_8_get_model_api(self):
        """Test get_model() API at various levels (PR #10353 implementation)"""
        method = "get_model() API (PR #10353 simulation)"
        print_header(f"Testing Method 8: {method}")
        
        successful_paths = []
        
        # First check if get_model() already exists (PR #10353 merged)
        if hasattr(self.llm.llm_engine, 'get_model'):
            print_info("Native get_model() found - PR #10353 may be merged")
            try:
                model = self.llm.llm_engine.get_model()
                state_dict = model.state_dict()
                print_success(method, f"Native get_model() works ({len(state_dict)} params)")
                successful_paths.append({
                    "path": "llm.llm_engine.get_model()",
                    "param_count": len(state_dict),
                    "native": True
                })
            except Exception as e:
                print_warning(f"Native get_model() failed: {e}")
        
        # If not found or failed, simulate PR #10353 implementation
        if not successful_paths:
            print_info("Simulating PR #10353 get_model() implementation...")
            
            # Implementation based on PR #10353 approach
            def simulate_get_model_v0(engine):
                """Simulate get_model() for V0 engine"""
                if hasattr(engine, 'model_executor'):
                    if hasattr(engine.model_executor, 'driver_worker'):
                        driver = engine.model_executor.driver_worker
                        if hasattr(driver, 'worker'):
                            worker = driver.worker
                        else:
                            worker = driver
                        
                        if hasattr(worker, 'model_runner'):
                            if hasattr(worker.model_runner, 'model'):
                                return worker.model_runner.model
                raise AttributeError("Cannot find model in V0 engine structure")
            
            def simulate_get_model_v1(engine):
                """Simulate get_model() for V1 engine - would require RPC"""
                # V1 engine uses multiprocess architecture
                # Direct model access is not possible without RPC
                raise NotImplementedError(
                    "V1 engine model access requires RPC implementation. "
                    "The model exists in a separate process and cannot be directly accessed. "
                    "PR #10353 would add proper RPC-based get_model() support."
                )
            
            # Try simulated implementation
            try:
                if self.results["engine_mode"] == "V0":
                    print_info("Applying V0 engine get_model() simulation...")
                    model = simulate_get_model_v0(self.llm.llm_engine)
                    state_dict = model.state_dict()
                    
                    print_success(method, f"Simulated get_model() works for V0 ({len(state_dict)} params)")
                    successful_paths.append({
                        "path": "simulate_get_model_v0(llm.llm_engine)",
                        "param_count": len(state_dict),
                        "simulated": True,
                        "engine": "V0"
                    })
                    
                    # Show how it would be implemented
                    print_info("\nPR #10353 would add this to LLMEngine:")
                    print("    def get_model(self) -> nn.Module:")
                    print("        return self.model_executor.driver_worker.worker.model_runner.model")
                    
                else:  # V1 engine
                    print_info("Attempting V1 engine get_model() simulation...")
                    try:
                        model = simulate_get_model_v1(self.llm.llm_engine)
                    except NotImplementedError as e:
                        print_warning(f"V1 simulation not possible: {e}")
                        
                        # Explain what PR #10353 would do for V1
                        print_info("\nPR #10353 would add RPC-based model access for V1:")
                        print("    def get_model(self) -> nn.Module:")
                        print("        # V1 implementation would use RPC to fetch model")
                        print("        # from the engine_core process")
                        print("        return self.engine_core.get_model_via_rpc()")
                        
            except AttributeError as e:
                print_failure(method, f"Simulation failed: {e}")
            except Exception as e:
                print_failure(method, f"Unexpected error in simulation: {e}")
        
        # Also test if we can monkey-patch get_model() to show how it would work
        if not hasattr(self.llm.llm_engine, 'get_model') and self.results["engine_mode"] == "V0":
            print_info("\nDemonstrating monkey-patch implementation...")
            
            def monkey_patch_get_model(self):
                """Monkey-patched get_model() implementation"""
                if hasattr(self, 'model_executor'):
                    return self.model_executor.driver_worker.worker.model_runner.model
                raise AttributeError("Cannot access model")
            
            # Apply monkey patch
            import types
            self.llm.llm_engine.get_model = types.MethodType(monkey_patch_get_model, self.llm.llm_engine)
            
            # Test monkey-patched version
            try:
                model = self.llm.llm_engine.get_model()
                state_dict = model.state_dict()
                print_success(method, f"Monkey-patched get_model() works ({len(state_dict)} params)")
                successful_paths.append({
                    "path": "llm.llm_engine.get_model() [monkey-patched]",
                    "param_count": len(state_dict),
                    "monkey_patched": True
                })
                
                print_info("This demonstrates how PR #10353 would work once merged")
                
            except Exception as e:
                print_warning(f"Monkey-patch test failed: {e}")
        
        # Check success
        if successful_paths:
            print_success(method, f"Found/simulated {len(successful_paths)} working get_model() implementation(s)")
            self.results["methods"][method] = {
                "success": True,
                "implementations": successful_paths,
                "pr_status": "Can be simulated for V0, requires RPC for V1"
            }
            self.results["successful_methods"].append(method)
            
            # Add implementation recommendation
            if self.results["engine_mode"] == "V0":
                self.results["recommendations"].append(
                    "Can implement get_model() locally while waiting for PR #10353"
                )
            
            return True
        else:
            print_failure(method, "No working get_model() implementation found")
            self.results["methods"][method] = {
                "success": False,
                "note": "PR #10353 would add this functionality",
                "engine_mode": self.results["engine_mode"]
            }
            self.results["failed_methods"].append(method)
            return False
    
    def test_method_7_reflection(self):
        """Use reflection to find all model-related methods"""
        method = "Reflection/Introspection"
        print_header(f"Testing Method 7: {method}")
        
        try:
            # Get all methods containing model/weight
            all_methods = {}
            
            # Check LLM object
            for name, method_obj in inspect.getmembers(self.llm, predicate=inspect.ismethod):
                if any(keyword in name.lower() for keyword in ['model', 'weight', 'state']):
                    all_methods[f"llm.{name}"] = method_obj
            
            # Check llm_engine
            for name, method_obj in inspect.getmembers(self.llm.llm_engine, predicate=inspect.ismethod):
                if any(keyword in name.lower() for keyword in ['model', 'weight', 'state']):
                    all_methods[f"llm.llm_engine.{name}"] = method_obj
            
            if all_methods:
                print_info(f"Found {len(all_methods)} relevant methods:")
                for method_name in list(all_methods.keys())[:10]:
                    print(f"  - {method_name}")
                
                # Try calling promising methods
                for method_name, method_obj in all_methods.items():
                    if 'get' in method_name.lower() and 'model' in method_name.lower():
                        try:
                            # Try calling with no arguments
                            result = method_obj()
                            if hasattr(result, 'state_dict'):
                                state_dict = result.state_dict()
                                print_success(method, f"Found via {method_name}() ({len(state_dict)} params)")
                                self.results["methods"][method] = {
                                    "success": True,
                                    "path": f"{method_name}()",
                                    "param_count": len(state_dict)
                                }
                                self.results["successful_methods"].append(method)
                                return True
                        except:
                            continue
            
            print_warning(f"{method}: Found {len(all_methods)} methods but none returned accessible model")
            self.results["methods"][method] = {
                "success": False,
                "methods_found": list(all_methods.keys())
            }
            self.results["failed_methods"].append(method)
            return False
            
        except Exception as e:
            print_failure(method, str(e))
            self.results["methods"][method] = {
                "success": False,
                "error": str(e)
            }
            self.results["failed_methods"].append(method)
            return False
    
    def generate_recommendations(self):
        """Generate recommendations based on test results"""
        print_header("Generating Recommendations")
        
        if self.results["successful_methods"]:
            print_success("Recommendation", f"Found {len(self.results['successful_methods'])} working method(s)")
            
            # Find best method
            best_method = self.results["successful_methods"][0]
            best_path = self.results["methods"][best_method].get("path", "Unknown")
            
            self.results["recommendations"].append(
                f"Use {best_method}: {best_path}"
            )
            
            if self.results["engine_mode"] == "V1" and "Classic V0 Path" not in self.results["successful_methods"]:
                self.results["recommendations"].append(
                    "V1 engine requires different access pattern than V0"
                )
        else:
            print_warning("No working methods found for model access")
            
            if self.results["engine_mode"] == "V1":
                self.results["recommendations"].append(
                    "Consider using VLLM_USE_V1=0 to force V0 engine mode"
                )
                self.results["recommendations"].append(
                    "Wait for official vLLM API for V1 model access"
                )
                self.results["recommendations"].append(
                    "Monitor https://github.com/vllm-project/vllm/issues/16607"
                )
            else:
                self.results["recommendations"].append(
                    "Check vLLM installation and model compatibility"
                )
    
    def save_results(self):
        """Save results to JSON file"""
        filename = f"vllm_model_access_results_{self.results['engine_mode']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print_info(f"Results saved to: {filename}")
    
    def run_all_tests(self):
        """Run all test methods"""
        if not self.setup():
            print_failure("Testing", "Failed to setup vLLM, aborting tests")
            return
        
        # Run all test methods
        self.test_method_1_classic_v0_path()
        self.test_method_2_attribute_exploration()
        self.test_method_3_private_attributes()
        self.test_method_4_worker_array()
        self.test_method_5_engine_core()
        self.test_method_6_runtime_api()
        self.test_method_7_reflection()
        self.test_method_8_get_model_api()  # New test for PR #10353
        
        # Generate recommendations
        self.generate_recommendations()
        
        # Print summary
        print_header("Test Summary")
        print_info(f"vLLM Version: {self.results['vllm_version']}")
        print_info(f"Engine Mode: {self.results['engine_mode']}")
        print_info(f"Successful Methods: {len(self.results['successful_methods'])}")
        print_info(f"Failed Methods: {len(self.results['failed_methods'])}")
        
        if self.results["successful_methods"]:
            print_success("Working Methods", ", ".join(self.results["successful_methods"]))
        
        if self.results["recommendations"]:
            print_header("Recommendations")
            for rec in self.results["recommendations"]:
                print(f"  • {rec}")
        
        # Save results
        self.save_results()


def main():
    parser = argparse.ArgumentParser(description="Test vLLM model access methods")
    parser.add_argument("--model", default="facebook/opt-125m", help="Model to test with")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--v0", action="store_true", help="Force V0 engine mode")
    
    args = parser.parse_args()
    
    # Set V0 mode if requested
    if args.v0:
        os.environ["VLLM_USE_V1"] = "0"
        print_info("Forcing V0 engine mode (VLLM_USE_V1=0)")
    
    # Run tests
    tester = VLLMModelAccessTester(model_name=args.model, verbose=args.verbose)
    tester.run_all_tests()


if __name__ == "__main__":
    main()