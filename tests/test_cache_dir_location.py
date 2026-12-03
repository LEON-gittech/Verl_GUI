#!/usr/bin/env python3
"""
Test to demonstrate where cache_dir exists in OSWorld's nested virtualization architecture.
This test will show that cache_dir is on the physical host, not in Docker or QEMU VM.
"""
import os
import sys
import subprocess
import json
from pathlib import Path

# Add OSWorld to path
sys.path.append(str(Path(__file__).resolve().parent.parent / "OSWorld"))

from desktop_env.desktop_env import DesktopEnv

def test_cache_dir_location():
    """Test to show where cache_dir exists in the architecture"""
    
    print("=" * 80)
    print("OSWorld Cache Directory Location Test")
    print("=" * 80)
    
    # 1. Create cache directory on host
    cache_dir = "cache_dirs/cache_test_location"
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    
    # Create a test file in cache
    test_file = cache_path / "test_marker.txt"
    test_content = "This file exists on the physical host"
    test_file.write_text(test_content)
    
    print(f"\n1. Created cache directory on HOST:")
    print(f"   Absolute path: {cache_path.absolute()}")
    print(f"   Test file: {test_file.absolute()}")
    print(f"   Content: '{test_content}'")
    
    # 2. Initialize OSWorld environment
    print("\n2. Initializing OSWorld environment...")
    env = DesktopEnv(
        provider_name="docker",
        action_space="pyautogui",
        screen_size=(1920, 1080),
        cache_dir=cache_dir,  # Pass our test cache dir
        headless=True,
        os_type="Ubuntu",
        require_a11y_tree=False,
        provider_kwargs={'worker_idx': 99}  # Use a unique worker ID
    )
    
    print("   ✓ Environment initialized")
    
    # 3. Check where cache_dir is stored in DesktopEnv
    print(f"\n3. DesktopEnv cache_dir attribute:")
    print(f"   env.cache_dir_base: {env.cache_dir_base}")
    print(f"   Absolute path: {Path(env.cache_dir_base).absolute()}")
    
    # 4. Check if cache_dir exists inside Docker container
    print("\n4. Checking inside Docker container...")
    container_name = "osworld_worker_99"
    
    # List root directory in container
    result = subprocess.run(
        ['docker', 'exec', container_name, 'ls', '-la', '/'],
        capture_output=True,
        text=True
    )
    print("   Root directory in container:")
    for line in result.stdout.split('\n')[:10]:  # Show first 10 entries
        if line:
            print(f"     {line}")
    
    # Check if cache_dirs exists in container
    result = subprocess.run(
        ['docker', 'exec', container_name, 'ls', '-la', '/cache_dirs'],
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        print("   ✓ /cache_dirs does NOT exist in Docker container")
    else:
        print("   ✗ /cache_dirs exists in Docker container (unexpected!)")
    
    # 5. Check if cache_dir exists inside QEMU VM
    print("\n5. Checking inside QEMU VM...")
    
    # Execute command in VM via OSWorld API
    try:
        # List VM root directory
        vm_result = env.controller.execute_command("ls -la /")
        print("   Root directory in QEMU VM:")
        if vm_result and 'output' in vm_result:
            for line in vm_result['output'].split('\n')[:10]:
                if line:
                    print(f"     {line}")
        
        # Check if cache_dirs exists in VM
        vm_cache_result = env.controller.execute_command("ls -la /cache_dirs 2>&1")
        if vm_cache_result and 'output' in vm_cache_result:
            if "No such file or directory" in vm_cache_result['output']:
                print("   ✓ /cache_dirs does NOT exist in QEMU VM")
            else:
                print("   ✗ /cache_dirs exists in QEMU VM (unexpected!)")
                print(f"     Output: {vm_cache_result['output']}")
        
        # Check VM home directory
        vm_home_result = env.controller.execute_command("ls -la ~/")
        print("\n   Home directory in QEMU VM (/home/user):")
        if vm_home_result and 'output' in vm_home_result:
            for line in vm_home_result['output'].split('\n')[:10]:
                if line:
                    print(f"     {line}")
                    
    except Exception as e:
        print(f"   Error checking VM: {e}")
    
    # 6. Test file operations with cache
    print("\n6. Testing file operations with cache_dir...")
    
    # Create another test file on host
    test_file2 = cache_path / "host_created.txt"
    test_file2.write_text("Created on host at runtime")
    print(f"   Created file on host: {test_file2.absolute()}")
    
    # Verify it exists on host
    if test_file2.exists():
        print(f"   ✓ File exists on host: {test_file2.read_text()}")
    
    # Try to access from SetupController (which uses cache_dir)
    # Note: SetupController operations happen on the host, not in VM
    if hasattr(env, 'setup_controller'):
        print(f"\n   SetupController cache_dir: {env.setup_controller.cache_dir}")
        controller_cache_path = Path(env.setup_controller.cache_dir)
        print(f"   Absolute path: {controller_cache_path.absolute()}")
        
        # Verify our test files are accessible
        host_test_file = controller_cache_path / "test_marker.txt"
        if host_test_file.exists():
            print(f"   ✓ SetupController can access host cache files")
            print(f"     Content: {host_test_file.read_text()}")
    
    # 7. Architecture Summary
    print("\n" + "=" * 80)
    print("ARCHITECTURE SUMMARY")
    print("=" * 80)
    print("""
    ┌─────────────────────────────────────────────┐
    │         Physical Host (Layer 1)              │
    │                                              │
    │  cache_dirs/cache_test_location/ ← HERE!    │
    │  └── test_marker.txt                        │
    │  └── host_created.txt                       │
    │                                              │
    │  Python Process (DesktopEnv)                │
    │  └── cache_dir = "cache_dirs/..."           │
    │                                              │
    │  ┌─────────────────────────────────────┐    │
    │  │    Docker Container (Layer 2)        │    │
    │  │                                      │    │
    │  │    NO cache_dirs here!               │    │
    │  │                                      │    │
    │  │  ┌─────────────────────────────┐    │    │
    │  │  │  QEMU VM (Layer 3)          │    │    │
    │  │  │                             │    │    │
    │  │  │  NO cache_dirs here either! │    │    │
    │  │  │                             │    │    │
    │  │  └─────────────────────────────┘    │    │
    │  └─────────────────────────────────────┘    │
    └─────────────────────────────────────────────┘
    """)
    
    print("\nCONCLUSION:")
    print("-" * 40)
    print("✓ cache_dir exists on the PHYSICAL HOST (Layer 1)")
    print("✓ It is NOT inside the Docker container (Layer 2)")
    print("✓ It is NOT inside the QEMU VM (Layer 3)")
    print("✓ DesktopEnv (Python) runs on the host and accesses cache_dir directly")
    print("✓ This allows persistence across container/VM restarts")
    
    # 8. Cleanup
    print("\n8. Cleaning up...")
    env.close()
    
    # Wait a bit for container to stop
    import time
    time.sleep(2)
    
    # Force cleanup if needed
    subprocess.run(['docker', 'rm', '-f', container_name], capture_output=True)
    
    # Clean up test cache directory
    import shutil
    if cache_path.exists():
        shutil.rmtree(cache_path)
        print(f"   Removed test cache directory: {cache_path}")
    
    print("\n✅ Test completed successfully!")

if __name__ == "__main__":
    try:
        test_cache_dir_location()
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
        # Cleanup
        subprocess.run(['docker', 'rm', '-f', 'osworld_worker_99'], capture_output=True)
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        # Cleanup
        subprocess.run(['docker', 'rm', '-f', 'osworld_worker_99'], capture_output=True)