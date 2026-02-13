#!/usr/bin/env python3
"""
Example client for TRELLIS.2 API
Shows various ways to use the API
"""

import requests
from pathlib import Path


def example_simple_generation(image_path: str, api_url: str = "http://localhost:8002"):
    """Example 1: Simple generation with defaults"""
    print("\n" + "="*70)
    print("Example 1: Simple Generation")
    print("="*70)
    
    url = f"{api_url}/generate_simple"
    
    with open(image_path, "rb") as f:
        files = {"prompt_image_file": f}
        data = {"seed": 42}
        
        print(f"Sending request to {url}...")
        response = requests.post(url, files=files, data=data, timeout=600)
    
    if response.status_code == 200:
        output_file = "output_simple.glb"
        with open(output_file, "wb") as f:
            f.write(response.content)
        
        seed_used = response.headers.get('X-Seed-Used')
        file_size = len(response.content) / (1024 * 1024)
        
        print(f"✓ Success!")
        print(f"  Seed: {seed_used}")
        print(f"  Output: {output_file}")
        print(f"  Size: {file_size:.2f} MB")
    else:
        print(f"✗ Failed: {response.status_code}")
        print(f"  Error: {response.json()}")


def example_custom_parameters(image_path: str, api_url: str = "http://localhost:8002"):
    """Example 2: Generation with custom parameters"""
    print("\n" + "="*70)
    print("Example 2: Custom Parameters (High Quality)")
    print("="*70)
    
    url = f"{api_url}/generate"
    
    with open(image_path, "rb") as f:
        files = {"prompt_image_file": f}
        data = {
            "seed": 123,
            "resolution": "1536",
            "decimation_target": 800000,
            "texture_size": 4096,
            "ss_steps": 18,
            "shape_steps": 18,
            "tex_steps": 18,
        }
        
        print(f"Sending request with custom parameters...")
        print(f"  Resolution: 1536")
        print(f"  Texture Size: 4096")
        print(f"  Steps: 18 (all stages)")
        response = requests.post(url, files=files, data=data, timeout=1200)
    
    if response.status_code == 200:
        output_file = "output_highquality.glb"
        with open(output_file, "wb") as f:
            f.write(response.content)
        
        seed_used = response.headers.get('X-Seed-Used')
        file_size = len(response.content) / (1024 * 1024)
        
        print(f"✓ Success!")
        print(f"  Seed: {seed_used}")
        print(f"  Output: {output_file}")
        print(f"  Size: {file_size:.2f} MB")
    else:
        print(f"✗ Failed: {response.status_code}")
        print(f"  Error: {response.json()}")


def example_fast_generation(image_path: str, api_url: str = "http://localhost:8002"):
    """Example 3: Fast generation with minimal quality"""
    print("\n" + "="*70)
    print("Example 3: Fast Generation (Low Quality)")
    print("="*70)
    
    url = f"{api_url}/generate"
    
    with open(image_path, "rb") as f:
        files = {"prompt_image_file": f}
        data = {
            "seed": 999,
            "resolution": "512",
            "decimation_target": 100000,
            "texture_size": 1024,
            "ss_steps": 8,
            "shape_steps": 8,
            "tex_steps": 8,
        }
        
        print(f"Sending request with fast parameters...")
        print(f"  Resolution: 512")
        print(f"  Texture Size: 1024")
        print(f"  Steps: 8 (all stages)")
        response = requests.post(url, files=files, data=data, timeout=300)
    
    if response.status_code == 200:
        output_file = "output_fast.glb"
        with open(output_file, "wb") as f:
            f.write(response.content)
        
        seed_used = response.headers.get('X-Seed-Used')
        file_size = len(response.content) / (1024 * 1024)
        
        print(f"✓ Success!")
        print(f"  Seed: {seed_used}")
        print(f"  Output: {output_file}")
        print(f"  Size: {file_size:.2f} MB")
    else:
        print(f"✗ Failed: {response.status_code}")
        print(f"  Error: {response.json()}")


def check_health(api_url: str = "http://localhost:8002"):
    """Check API health"""
    print("\n" + "="*70)
    print("Checking API Health")
    print("="*70)
    
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        response.raise_for_status()
        
        health = response.json()
        print(f"Status: {health['status']}")
        print(f"Model Loaded: {health['model_loaded']}")
        print(f"CUDA Available: {health['cuda_available']}")
        print(f"GPU Memory: {health['gpu_memory_allocated']}")
        print("✓ API is healthy")
        return True
    except Exception as e:
        print(f"✗ Health check failed: {e}")
        print("\nMake sure the API server is running:")
        print("  ./start_api_server.sh")
        return False


if __name__ == "__main__":
    import sys
    
    api_url = "http://localhost:8002"
    
    # Check health first
    if not check_health(api_url):
        sys.exit(1)
    
    # Get image path
    if len(sys.argv) < 2:
        print("\n" + "="*70)
        print("Usage: python example_client.py <image_path>")
        print("="*70)
        print("\nThis will run three examples:")
        print("  1. Simple generation (default settings)")
        print("  2. High quality generation (1536, steps=18)")
        print("  3. Fast generation (512, steps=8)")
        print("\nExample:")
        print("  python example_client.py assets/example_image/chair.png")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not Path(image_path).exists():
        print(f"✗ Error: Image not found: {image_path}")
        sys.exit(1)
    
    print(f"\nProcessing image: {image_path}")
    print(f"API URL: {api_url}")
    
    # Run examples
    try:
        # Example 1: Simple
        example_simple_generation(image_path, api_url)
        
        # Example 2: High quality (commented out by default - takes longer)
        # example_custom_parameters(image_path, api_url)
        
        # Example 3: Fast
        # example_fast_generation(image_path, api_url)
        
        print("\n" + "="*70)
        print("All examples completed!")
        print("="*70)
        print("\nGenerated files:")
        print("  - output_simple.glb")
        # print("  - output_highquality.glb")
        # print("  - output_fast.glb")
        print("\nUncomment other examples in the script to generate more variants.")
        
    except KeyboardInterrupt:
        print("\n\n✗ Interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")


