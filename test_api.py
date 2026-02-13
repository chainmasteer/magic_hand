#!/usr/bin/env python3
"""
Test client for TRELLIS.2 API
"""

import sys
import requests
from pathlib import Path


def test_api(image_path: str, seed: int = -1, api_url: str = "http://localhost:8002"):
    """Test the TRELLIS.2 API with an image"""
    
    print("="*70)
    print("TRELLIS.2 API Test Client")
    print("="*70)
    print(f"Image: {image_path}")
    print(f"Seed: {seed}")
    print(f"API URL: {api_url}")
    print()
    
    # Check if image exists
    if not Path(image_path).exists():
        print(f"❌ Error: Image not found: {image_path}")
        return
    
    # Check health
    print("Checking API health...")
    try:
        health_response = requests.get(f"{api_url}/health", timeout=5)
        health_response.raise_for_status()
        health = health_response.json()
        print(f"✓ API Status: {health['status']}")
        print(f"✓ Model Loaded: {health['model_loaded']}")
        print(f"✓ CUDA Available: {health['cuda_available']}")
        print(f"✓ GPU Memory: {health['gpu_memory_allocated']}")
        print()
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        print("Make sure the API server is running:")
        print(f"  python api_server.py --host 0.0.0.0 --port 8002")
        return
    
    # Send generation request
    print("Sending generation request...")
    print("This may take several minutes depending on resolution...")
    print()
    
    try:
        with open(image_path, 'rb') as f:
            files = {'prompt_image_file': f}
            data = {'seed': seed}
            
            response = requests.post(
                f"{api_url}/generate_simple",
                files=files,
                data=data,
                timeout=600  # 10 minutes timeout
            )
        
        response.raise_for_status()
        
        # Get metadata from headers
        seed_used = response.headers.get('X-Seed-Used', 'unknown')
        resolution = response.headers.get('X-Resolution', 'unknown')
        
        # Save output
        output_filename = f"output_seed{seed_used}.glb"
        with open(output_filename, 'wb') as f:
            f.write(response.content)
        
        file_size = len(response.content) / (1024 * 1024)
        
        print("="*70)
        print("✓ SUCCESS!")
        print("="*70)
        print(f"Seed Used: {seed_used}")
        print(f"Resolution: {resolution}")
        print(f"Output File: {output_filename}")
        print(f"File Size: {file_size:.2f} MB")
        print("="*70)
        
    except requests.exceptions.Timeout:
        print("❌ Request timed out. Generation may take longer for high resolutions.")
    except requests.exceptions.RequestException as e:
        print(f"❌ Request failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            try:
                error_detail = e.response.json()
                print(f"Error details: {error_detail}")
            except:
                print(f"Response: {e.response.text}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_api.py <image_path> [seed] [api_url]")
        print()
        print("Examples:")
        print("  python test_api.py image.png")
        print("  python test_api.py image.png 42")
        print("  python test_api.py image.png 42 http://localhost:8002")
        sys.exit(1)
    
    image_path = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else -1
    api_url = sys.argv[3] if len(sys.argv) > 3 else "http://localhost:8002"
    
    test_api(image_path, seed, api_url)


