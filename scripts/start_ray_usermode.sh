#!/bin/bash
"""
Start Ray in user mode with Docker resources properly configured.
This version doesn't require sudo but may not have full KVM access.
"""

# Get the script's directory and project root
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Check if .venv exists and activate it if not already activated
if [ -z "$VIRTUAL_ENV" ] && [ -d "$PROJECT_ROOT/.venv" ]; then
    echo "Activating project .venv..."
    source "$PROJECT_ROOT/.venv/bin/activate"
fi

# Parse arguments
NODE_TYPE=${1:-head}
RAY_HEAD_IP=${2:-$(hostname -I | awk '{print $1}')}
RAY_PORT=${3:-2468}
DOCKER_SLOTS=${4:-8}
INCLUDE_CLEANER=${5:-1}

# Get current node IP
CURRENT_IP=$(hostname -I | awk '{print $1}')

echo "Starting Ray in user mode..."
echo "Configuration:"
echo "  Node Type: $NODE_TYPE"
echo "  Ray Head IP: $RAY_HEAD_IP"
echo "  Ray Port: $RAY_PORT"
echo "  Docker Slots: $DOCKER_SLOTS"
echo "  Include Cleaner: $INCLUDE_CLEANER"
echo "  Current Node IP: $CURRENT_IP"

# Build resources string
if [ "$INCLUDE_CLEANER" = "1" ]; then
    RESOURCES="{\"docker:$CURRENT_IP\": $DOCKER_SLOTS, \"docker_cleaner\": 1}"
else
    RESOURCES="{\"docker:$CURRENT_IP\": $DOCKER_SLOTS}"
fi

echo "Resources: $RESOURCES"

# Check if Ray is already running
if ray status &>/dev/null 2>&1; then
    echo "Ray is already running. Stopping it first..."
    ray stop --force
    sleep 2
fi

# Start Ray based on node type
if [ "$NODE_TYPE" = "head" ]; then
    echo "Starting Ray head node..."
    ray start --head --port=$RAY_PORT --resources="$RESOURCES" --disable-usage-stats
else
    echo "Starting Ray worker node..."
    ray start --address=$RAY_HEAD_IP:$RAY_PORT --resources="$RESOURCES" --disable-usage-stats
fi

# Check if Ray started successfully
if ray status &>/dev/null 2>&1; then
    echo "✓ Ray started successfully"
    
    # Show cluster resources
    echo -e "\nCluster resources:"
    ray status | grep -E "docker:|docker_cleaner|CPU|Memory" || true
    
    # Try to check KVM access (informational only)
    echo -e "\nKVM access check:"
    if [ -e /dev/kvm ]; then
        if [ -r /dev/kvm ]; then
            echo "✓ /dev/kvm is readable"
        else
            echo "⚠️ /dev/kvm exists but not readable (may affect performance)"
            echo "  Consider using the sudo version: scripts/start_ray_with_kvm.sh"
        fi
    else
        echo "✗ /dev/kvm not found"
    fi
else
    echo "✗ Failed to start Ray"
    exit 1
fi

echo -e "\nRay started successfully in user mode!"
echo "Note: For full KVM access, use scripts/start_ray_with_kvm.sh with sudo"