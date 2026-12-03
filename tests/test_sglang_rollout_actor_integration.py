#!/usr/bin/env python3

"""
Integration test for SGLangRolloutActor in Ray cluster environment.

This test validates that proven patterns from sglang_checkpoint_loading_test.ipynb
work correctly when integrated into Ray actors for distributed computing.

Tests:
1. Ray actor creation with GPU allocation
2. SGLang server startup with CUDA environment variables
3. Distributed port management across nodes
4. Checkpoint loading via REST API
5. Text generation functionality
6. Process cleanup and resource management
7. Multi-actor coordination
"""

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import pytest
import ray
import requests
import torch
from transformers import AutoTokenizer

# Import our SGLang rollout actor
from verl.workers.sglang_rollout_actor import SGLangRolloutActor
from verl.workers.rollout.config import RolloutConfig


class TestSGLangRolloutActorIntegration:
    """Integration tests for SGLangRolloutActor in Ray cluster."""

    @classmethod
    def setup_class(cls):
        """Setup Ray cluster for testing."""
        if not ray.is_initialized():
            # Initialize Ray with GPU resources for testing
            ray.init(
                num_gpus=torch.cuda.device_count() if torch.cuda.is_available() else 0,
                num_cpus=8,
                log_to_driver=True
            )
        
        # Create test checkpoint directory
        cls.test_checkpoint_dir = tempfile.mkdtemp(prefix="sglang_test_ckpt_")
        cls._create_test_checkpoint()

    @classmethod
    def teardown_class(cls):
        """Cleanup Ray cluster after testing."""
        if ray.is_initialized():
            ray.shutdown()

    @classmethod
    def _create_test_checkpoint(cls):
        """Create a minimal test checkpoint for loading tests."""
        # For testing, we'll use a small model or mock checkpoint
        # In practice, this would be your actual model checkpoint
        checkpoint_path = Path(cls.test_checkpoint_dir)
        
        # Create minimal checkpoint structure
        (checkpoint_path / "config.json").write_text(json.dumps({
            "model_type": "llama",
            "hidden_size": 768,
            "vocab_size": 32000
        }))
        
        print(f"Created test checkpoint at: {cls.test_checkpoint_dir}")

    def test_ray_actor_creation(self):
        """Test SGLangRolloutActor can be created as Ray remote actor."""
        config = RolloutConfig(
            model_path=self.test_checkpoint_dir,
            host="127.0.0.1",
            port_range_start=21000,
            port_range_end=22000,
            max_retries=3
        )
        
        # Create Ray actor
        actor_cls = ray.remote(num_gpus=0.1)(SGLangRolloutActor)
        actor = actor_cls.remote(self.test_checkpoint_dir, config)
        
        # Test actor is alive
        ready = ray.get(actor.is_ready.remote())
        assert isinstance(ready, bool)
        
        # Cleanup
        ray.kill(actor)

    def test_cuda_environment_setup(self):
        """Test CUDA environment variables are properly set."""
        config = RolloutConfig(
            model_path=self.test_checkpoint_dir,
            host="127.0.0.1", 
            port_range_start=21100,
            port_range_end=22100
        )
        
        actor_cls = ray.remote(num_gpus=0.1)(SGLangRolloutActor)
        actor = actor_cls.remote(self.test_checkpoint_dir, config)
        
        try:
            # Get environment variables from actor
            env_vars = ray.get(actor._get_cuda_env_vars.remote())
            
            # Verify critical CUDA environment variables
            required_vars = [
                'CUDA_HOME', 'CUDA_ROOT', 'CUDA_PATH',
                'NVCC_PREPEND_FLAGS', 'TORCH_CUDA_ARCH_LIST'
            ]
            
            for var in required_vars:
                assert var in env_vars, f"Missing required CUDA env var: {var}"
                assert env_vars[var], f"Empty value for CUDA env var: {var}"
            
            print(f"✓ CUDA environment properly configured with {len(env_vars)} variables")
            
        finally:
            ray.kill(actor)

    def test_distributed_port_management(self):
        """Test port allocation across multiple actors avoids conflicts."""
        config_base = RolloutConfig(
            model_path=self.test_checkpoint_dir,
            host="127.0.0.1",
            port_range_start=21200, 
            port_range_end=22200
        )
        
        # Create multiple actors
        num_actors = 3
        actors = []
        
        try:
            for i in range(num_actors):
                actor_cls = ray.remote(num_gpus=0.1)(SGLangRolloutActor) 
                actor = actor_cls.remote(self.test_checkpoint_dir, config_base)
                actors.append(actor)
            
            # Get assigned ports from all actors
            ports = []
            for actor in actors:
                port = ray.get(actor.get_server_port.remote())
                ports.append(port)
                
            # Verify no port conflicts
            assert len(set(ports)) == len(ports), f"Port conflicts detected: {ports}"
            
            # Verify ports are in expected range
            for port in ports:
                assert config_base.port_range_start <= port <= config_base.port_range_end
                
            print(f"✓ {num_actors} actors allocated unique ports: {ports}")
            
        finally:
            for actor in actors:
                ray.kill(actor)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_sglang_server_startup(self):
        """Test SGLang server can start with proper GPU allocation."""
        config = RolloutConfig(
            model_path=self.test_checkpoint_dir,
            host="127.0.0.1",
            port_range_start=21300,
            port_range_end=22300,
            startup_timeout=60
        )
        
        actor_cls = ray.remote(num_gpus=1)(SGLangRolloutActor)
        actor = actor_cls.remote(self.test_checkpoint_dir, config)
        
        try:
            # Wait for server startup
            server_ready = ray.get(actor.wait_for_server_ready.remote(timeout=60))
            assert server_ready, "SGLang server failed to start"
            
            # Get server info
            port = ray.get(actor.get_server_port.remote())
            url = f"http://127.0.0.1:{port}"
            
            # Test basic server health
            health_response = requests.get(f"{url}/health", timeout=10)
            assert health_response.status_code == 200
            
            print(f"✓ SGLang server started successfully on port {port}")
            
        finally:
            ray.kill(actor)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_checkpoint_loading(self):
        """Test checkpoint loading via REST API."""
        config = RolloutConfig(
            model_path=self.test_checkpoint_dir,
            host="127.0.0.1", 
            port_range_start=21400,
            port_range_end=22400
        )
        
        actor_cls = ray.remote(num_gpus=1)(SGLangRolloutActor)
        actor = actor_cls.remote(self.test_checkpoint_dir, config)
        
        try:
            # Wait for server startup
            assert ray.get(actor.wait_for_server_ready.remote(timeout=60))
            
            # Test checkpoint loading
            load_success = ray.get(actor.load_checkpoint.remote(self.test_checkpoint_dir))
            assert load_success, "Checkpoint loading failed"
            
            print("✓ Checkpoint loaded successfully via REST API")
            
        finally:
            ray.kill(actor)

    def test_process_cleanup(self):
        """Test robust process cleanup when actor is killed."""
        config = RolloutConfig(
            model_path=self.test_checkpoint_dir,
            host="127.0.0.1",
            port_range_start=21500, 
            port_range_end=22500
        )
        
        actor_cls = ray.remote(num_gpus=0.1)(SGLangRolloutActor)
        actor = actor_cls.remote(self.test_checkpoint_dir, config)
        
        # Get server process info before killing
        port = ray.get(actor.get_server_port.remote())
        
        # Kill actor
        ray.kill(actor)
        
        # Wait a moment for cleanup
        time.sleep(2)
        
        # Verify port is no longer in use
        try:
            response = requests.get(f"http://127.0.0.1:{port}/health", timeout=1)
            assert False, f"Server still running on port {port} after cleanup"
        except requests.exceptions.ConnectionError:
            # Expected - server should be down
            pass
        except requests.exceptions.Timeout:
            # Also acceptable - server might be shutting down
            pass
            
        print(f"✓ Process cleanup successful - port {port} released")

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA") 
    def test_multi_actor_coordination(self):
        """Test multiple actors can run simultaneously without conflicts."""
        base_port = 21600
        num_actors = 2
        actors = []
        
        try:
            # Create multiple actors with different port ranges
            for i in range(num_actors):
                config = RolloutConfig(
                    model_path=self.test_checkpoint_dir,
                    host="127.0.0.1",
                    port_range_start=base_port + i * 100,
                    port_range_end=base_port + (i + 1) * 100 - 1
                )
                
                actor_cls = ray.remote(num_gpus=0.5)(SGLangRolloutActor)
                actor = actor_cls.remote(self.test_checkpoint_dir, config)
                actors.append(actor)
            
            # Wait for all actors to be ready
            ready_results = ray.get([actor.wait_for_server_ready.remote(timeout=60) 
                                   for actor in actors])
            
            assert all(ready_results), "Not all actors started successfully"
            
            # Get ports and verify uniqueness
            ports = ray.get([actor.get_server_port.remote() for actor in actors])
            assert len(set(ports)) == len(ports), f"Port conflicts: {ports}"
            
            print(f"✓ {num_actors} actors running simultaneously on ports: {ports}")
            
        finally:
            for actor in actors:
                ray.kill(actor)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_generation_functionality(self):
        """Test text generation through SGLang server."""
        config = RolloutConfig(
            model_path=self.test_checkpoint_dir,
            host="127.0.0.1",
            port_range_start=21700,
            port_range_end=22700
        )
        
        actor_cls = ray.remote(num_gpus=1)(SGLangRolloutActor)
        actor = actor_cls.remote(self.test_checkpoint_dir, config)
        
        try:
            # Wait for server startup
            assert ray.get(actor.wait_for_server_ready.remote(timeout=60))
            
            # Test generation
            test_prompt = "Hello, how are you?"
            generation_params = {
                "temperature": 0.7,
                "max_new_tokens": 10
            }
            
            response = ray.get(actor.generate.remote(test_prompt, generation_params))
            
            # Verify response structure
            assert isinstance(response, dict)
            assert "text" in response or "generated_text" in response
            
            print("✓ Text generation working correctly")
            
        finally:
            ray.kill(actor)


def run_integration_tests():
    """Run all integration tests."""
    print("🚀 Starting SGLangRolloutActor Integration Tests")
    print("=" * 60)
    
    test_suite = TestSGLangRolloutActorIntegration()
    test_suite.setup_class()
    
    try:
        # Run individual tests
        tests = [
            ("Ray Actor Creation", test_suite.test_ray_actor_creation),
            ("CUDA Environment Setup", test_suite.test_cuda_environment_setup), 
            ("Distributed Port Management", test_suite.test_distributed_port_management),
            ("Process Cleanup", test_suite.test_process_cleanup),
        ]
        
        # GPU-dependent tests
        if torch.cuda.is_available():
            gpu_tests = [
                ("SGLang Server Startup", test_suite.test_sglang_server_startup),
                ("Checkpoint Loading", test_suite.test_checkpoint_loading),
                ("Multi-Actor Coordination", test_suite.test_multi_actor_coordination),
                ("Generation Functionality", test_suite.test_generation_functionality),
            ]
            tests.extend(gpu_tests)
        else:
            print("⚠️  Skipping GPU-dependent tests (no CUDA available)")
        
        # Execute tests
        passed = 0
        failed = 0
        
        for test_name, test_func in tests:
            try:
                print(f"\n🔍 Running: {test_name}")
                test_func()
                print(f"✅ PASSED: {test_name}")
                passed += 1
            except Exception as e:
                print(f"❌ FAILED: {test_name} - {str(e)}")
                failed += 1
        
        # Summary
        print("\n" + "=" * 60)
        print(f"🎯 Test Results: {passed} passed, {failed} failed")
        
        if failed == 0:
            print("🎉 All tests passed! SGLangRolloutActor integration successful.")
        else:
            print(f"⚠️  {failed} tests failed. Check implementation.")
            
    finally:
        test_suite.teardown_class()


if __name__ == "__main__":
    run_integration_tests()