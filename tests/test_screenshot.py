import requests
import time
import os

def check_and_save_screenshot(port=5002, save_dir="screenshots"):
    """Check screenshot endpoint and save the image if successful."""
    
    # Create save directory if it doesn't exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        print(f"Created directory: {save_dir}")
    
    try:
        # Use localhost for container readiness check (internal communication)
        # This is different from browser connections which need the actual host IP
        url = f"http://localhost:{port}/screenshot"
        print(f"[DOCKER] Attempting GET request to {url}")
        
        response = requests.get(url, timeout=(10, 10))
        
        print(f"[DOCKER] Screenshot request returned status: {response.status_code}")
        
        if response.status_code == 200:
            # Save screenshot with timestamp
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"{save_dir}/screenshot_port{port}_{timestamp}.png"
            
            with open(filename, 'wb') as f:
                f.write(response.content)
            
            file_size = len(response.content)
            print(f"✅ Screenshot saved successfully!")
            print(f"   File: {filename}")
            print(f"   Size: {file_size:,} bytes ({file_size/1024:.1f} KB)")
            
            # Also check content type
            content_type = response.headers.get('Content-Type', 'unknown')
            print(f"   Content-Type: {content_type}")
            
            return True
        else:
            print(f"❌ Failed to get screenshot. Status code: {response.status_code}")
            if response.text:
                print(f"   Response: {response.text[:200]}")
            return False
            
    except requests.exceptions.Timeout as e:
        print(f"[DOCKER] Screenshot request timeout: {e}")
        return False
    except requests.exceptions.ConnectionError as e:
        print(f"[DOCKER] Screenshot request connection error: {e}")
        return False
    except Exception as e:
        print(f"[DOCKER] Screenshot request unexpected error: {type(e).__name__}: {e}")
        return False

def test_multiple_ports(ports=None):
    """Test multiple ports to find working containers."""
    if ports is None:
        # Common ports used by OSWorld containers
        ports = [5000, 5001, 5002, 5003, 5004]
    
    print(f"\nTesting ports: {ports}")
    print("="*50)
    
    working_ports = []
    for port in ports:
        print(f"\nTesting port {port}...")
        if check_and_save_screenshot(port):
            working_ports.append(port)
            print(f"Port {port}: ✅ Working")
        else:
            print(f"Port {port}: ❌ Not working")
    
    print("\n" + "="*50)
    print(f"Summary: {len(working_ports)}/{len(ports)} ports working")
    if working_ports:
        print(f"Working ports: {working_ports}")
    
    return working_ports

if __name__ == "__main__":
    import sys
    
    # Check if port is provided as argument
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
            print(f"Testing specific port: {port}")
            check_and_save_screenshot(port)
        except ValueError:
            print(f"Invalid port: {sys.argv[1]}")
            print("Usage: python test_screenshot.py [port]")
    else:
        # Test default port 5002 first
        print("Testing default port 5002...")
        if not check_and_save_screenshot(5002):
            print("\nDefault port failed, scanning other common ports...")
            test_multiple_ports()
