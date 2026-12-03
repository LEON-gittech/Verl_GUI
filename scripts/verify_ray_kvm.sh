#!/bin/bash
"""
Quick verification script to check if Ray cluster has proper KVM access.
Run this after starting Ray with scripts/start_ray_with_kvm.sh
"""

echo "========================================="
echo "Ray KVM Configuration Verification"
echo "========================================="

# 1. Check Ray is running
echo -e "\n[1] Checking Ray cluster..."
if ray status &>/dev/null; then
    echo "✓ Ray is running"
else
    echo "✗ Ray is not running"
    echo "  Start with: bash scripts/start_ray_with_kvm.sh"
    exit 1
fi

# 2. Check Docker resources
echo -e "\n[2] Checking Docker resources..."
ray status | grep -E "docker:|docker_cleaner" || echo "✗ No Docker resources found"

# 3. Quick Python test
echo -e "\n[3] Testing KVM access in Ray actors..."
python3 -c "
import ray
import os

@ray.remote
class KVMTest:
    def check(self):
        kvm_exists = os.path.exists('/dev/kvm')
        kvm_accessible = False
        if kvm_exists:
            try:
                with open('/dev/kvm', 'r') as f:
                    pass
                kvm_accessible = True
            except:
                pass
        
        # Check cgroup
        cgroup_info = 'unknown'
        try:
            with open(f'/proc/{os.getpid()}/cgroup', 'r') as f:
                content = f.read()
                if 'ray' in content.lower():
                    cgroup_info = 'in_ray_cgroup'
                else:
                    cgroup_info = 'not_in_ray_cgroup'
        except:
            pass
            
        return {
            'kvm_exists': kvm_exists,
            'kvm_accessible': kvm_accessible,
            'cgroup': cgroup_info,
            'pid': os.getpid()
        }

try:
    ray.init(address='auto', ignore_reinit_error=True)
    
    # Test on each Docker node
    resources = ray.cluster_resources()
    docker_nodes = [r for r in resources.keys() if 'docker:' in r and 'cleaner' not in r]
    
    print(f'Testing {len(docker_nodes)} Docker nodes...')
    
    success_count = 0
    for node in docker_nodes:
        actor = KVMTest.options(resources={node: 0.1}).remote()
        result = ray.get(actor.check.remote())
        
        node_ip = node.split(':')[1] if ':' in node else node
        status = '✓' if result['kvm_accessible'] else '✗'
        print(f'{status} Node {node_ip}: KVM exists={result[\"kvm_exists\"]}, accessible={result[\"kvm_accessible\"]}, cgroup={result[\"cgroup\"]}')
        
        if result['kvm_accessible']:
            success_count += 1
        
        ray.kill(actor)
    
    print(f'\nSummary: {success_count}/{len(docker_nodes)} nodes have KVM access')
    
    if success_count == len(docker_nodes):
        print('✓ All nodes have KVM access - fix is working!')
    elif success_count > 0:
        print('⚠️  Some nodes have KVM access - partial fix')
    else:
        print('✗ No nodes have KVM access - fix failed')
    
    ray.shutdown()
    
except Exception as e:
    print(f'Error: {e}')
" 2>/dev/null

echo -e "\n========================================="