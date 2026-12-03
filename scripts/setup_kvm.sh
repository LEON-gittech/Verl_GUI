#!/bin/bash
# Setup KVM access for current user
# Run this on each node to enable KVM access in user mode

CURRENT_USER=$(whoami)

echo "========================================="
echo "KVM Access Setup"
echo "========================================="
echo "User: $CURRENT_USER"
echo "========================================="

# Check if /dev/kvm exists
if [ ! -e /dev/kvm ]; then
    echo "✗ /dev/kvm does not exist. Trying to load KVM module..."
    sudo modprobe kvm_intel 2>/dev/null || sudo modprobe kvm_amd 2>/dev/null
    
    if [ ! -e /dev/kvm ]; then
        echo "✗ Failed to enable KVM. Check BIOS virtualization settings."
        exit 1
    fi
fi

# Check if kvm group exists, create if not
if ! grep -q "^kvm:" /etc/group; then
    echo "Creating kvm group..."
    sudo groupadd kvm
fi

# Add user to kvm group
echo "Adding $CURRENT_USER to kvm group..."
sudo usermod -a -G kvm $CURRENT_USER

# Set proper permissions on /dev/kvm
echo "Setting /dev/kvm permissions..."
sudo chown root:kvm /dev/kvm
sudo chmod 660 /dev/kvm

# Also set immediate access for current session (temporary)
echo "Setting immediate access (temporary)..."
sudo chmod 666 /dev/kvm

# Verify
echo ""
echo "Current /dev/kvm permissions:"
ls -la /dev/kvm

# Check if accessible
if [ -r /dev/kvm ]; then
    echo ""
    echo "✓ SUCCESS: KVM is now accessible!"
else
    echo ""
    echo "⚠️  KVM group added but not active in current session"
    echo "   Run: newgrp kvm"
    echo "   Or log out and log back in"
fi

# Show user groups
echo ""
echo "User groups:"
groups $CURRENT_USER

echo ""
echo "========================================="
echo "Setup Complete!"
echo "========================================="
echo "Next steps:"
echo "1. Run: newgrp kvm (for current session)"
echo "2. Or log out and log back in (permanent)"
echo "3. Then start Ray with: bash scripts/start_ray_usermode.sh"
echo "========================================="