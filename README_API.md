# TRELLIS.2 FastAPI Server

Production-ready FastAPI server for generating 3D models from images using TRELLIS.2.

## Features

- 🚀 **RESTful API** - Standard HTTP endpoints
- 📸 **Single Image Input** - Generate 3D from one image
- ⚙️ **Full Control** - Adjust all generation parameters
- 🎯 **Simple Mode** - Quick generation with defaults
- 📊 **Health Checks** - Monitor server status
- 📖 **Auto Documentation** - Interactive Swagger UI

## Installation

```bash
# Navigate to TRELLIS.2 directory
cd /root/TRELLIS.2

# Dependencies should already be installed from main TRELLIS.2 setup
# Additional requirement:
pip install fastapi uvicorn python-multipart loguru
```

## Starting the Server

### Basic

```bash
python api_server.py
```

Server will start on `http://0.0.0.0:8002`

### With Custom Settings

```bash
python api_server.py --host 0.0.0.0 --port 8002
```

### With Auto-Reload (Development)

```bash
python api_server.py --reload
```

## API Endpoints

### 1. POST `/generate` - Full Control Generation

Generate 3D model with complete parameter control.

**Parameters:**
- `prompt_image_file` (file, required): Input image (PNG/JPG, alpha channel preferred)
- `seed` (int, default=-1): Random seed (-1 for random)
- `resolution` (str, default="1024"): Resolution (512, 1024, or 1536)
- `decimation_target` (int, default=500000): Target face count
- `texture_size` (int, default=2048): Texture resolution (1024, 2048, 4096)

**Sparse Structure Parameters:**
- `ss_steps` (int, default=12): Sampling steps
- `ss_guidance_strength` (float, default=7.5)
- `ss_guidance_rescale` (float, default=0.7)
- `ss_rescale_t` (float, default=5.0)

**Shape Parameters:**
- `shape_steps` (int, default=12)
- `shape_guidance_strength` (float, default=7.5)
- `shape_guidance_rescale` (float, default=0.5)
- `shape_rescale_t` (float, default=3.0)

**Texture Parameters:**
- `tex_steps` (int, default=12)
- `tex_guidance_strength` (float, default=1.0)
- `tex_guidance_rescale` (float, default=0.0)
- `tex_rescale_t` (float, default=3.0)

**Advanced Mesh Parameters:**
- `remesh` (bool, default=true)
- `remesh_band` (int, default=1)
- `remesh_project` (int, default=0)

**Response:** GLB file (binary)

**Headers:**
- `X-Seed-Used`: Actual seed used for generation
- `X-Resolution`: Resolution used

### 2. POST `/generate_simple` - Quick Generation

Generate 3D model with default parameters.

**Parameters:**
- `prompt_image_file` (file, required)
- `seed` (int, default=-1)

**Response:** GLB file (binary)

### 3. GET `/health` - Health Check

Check server status and GPU memory.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "cuda_available": true,
  "gpu_memory_allocated": "15.23 GB"
}
```

### 4. GET `/` - API Info

Get API information and available endpoints.

### 5. GET `/docs` - Interactive Documentation

Access Swagger UI for interactive API testing.

## Usage Examples

### Using curl

#### Simple Generation

```bash
curl -X POST "http://localhost:8002/generate_simple" \
  -F "prompt_image_file=@input.png" \
  -F "seed=42" \
  -o output.glb
```

#### Full Control

```bash
curl -X POST "http://localhost:8002/generate" \
  -F "prompt_image_file=@input.png" \
  -F "seed=42" \
  -F "resolution=1536" \
  -F "decimation_target=1000000" \
  -F "texture_size=4096" \
  -F "ss_steps=24" \
  -F "shape_steps=24" \
  -F "tex_steps=24" \
  -o output_highres.glb
```

#### Health Check

```bash
curl http://localhost:8002/health
```

### Using Python

```python
import requests

# Simple generation
url = "http://localhost:8002/generate_simple"

with open("input.png", "rb") as f:
    files = {"prompt_image_file": f}
    data = {"seed": 42}
    
    response = requests.post(url, files=files, data=data)

if response.status_code == 200:
    with open("output.glb", "wb") as f:
        f.write(response.content)
    print(f"✓ Success! Seed used: {response.headers.get('X-Seed-Used')}")
else:
    print(f"✗ Error: {response.json()}")
```

### Using the Test Script

```bash
# Basic test
python test_api.py input.png

# With specific seed
python test_api.py input.png 42

# With custom API URL
python test_api.py input.png 42 http://your-server:8002
```

## Parameter Guidelines

### Resolution

| Resolution | Quality | Generation Time | VRAM Required |
|------------|---------|-----------------|---------------|
| 512        | Low     | ~30 seconds     | ~8 GB         |
| 1024       | Medium  | ~1-2 minutes    | ~12 GB        |
| 1536       | High    | ~3-5 minutes    | ~20 GB        |

### Sampling Steps

- **Low (8-12)**: Faster, lower quality
- **Medium (12-18)**: Balanced (recommended)
- **High (24-36)**: Slower, higher quality

### Decimation Target

- **100,000**: Low poly (game assets)
- **500,000**: Medium poly (default)
- **1,000,000**: High poly (detailed models)

### Texture Size

- **1024**: Fast, lower quality
- **2048**: Balanced (default)
- **4096**: High quality, slower

## Performance Tips

### For Faster Generation

```bash
curl -X POST "http://localhost:8002/generate" \
  -F "prompt_image_file=@input.png" \
  -F "resolution=512" \
  -F "ss_steps=8" \
  -F "shape_steps=8" \
  -F "tex_steps=8" \
  -F "decimation_target=100000" \
  -F "texture_size=1024" \
  -o output_fast.glb
```

### For Best Quality

```bash
curl -X POST "http://localhost:8002/generate" \
  -F "prompt_image_file=@input.png" \
  -F "resolution=1536" \
  -F "ss_steps=24" \
  -F "shape_steps=24" \
  -F "tex_steps=24" \
  -F "decimation_target=1000000" \
  -F "texture_size=4096" \
  -o output_best.glb
```

## Batch Processing

### Process Multiple Images

```python
import requests
from pathlib import Path

api_url = "http://localhost:8002/generate_simple"
image_dir = Path("images")
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

for image_path in image_dir.glob("*.png"):
    print(f"Processing {image_path.name}...")
    
    with open(image_path, "rb") as f:
        files = {"prompt_image_file": f}
        data = {"seed": 42}
        
        response = requests.post(api_url, files=files, data=data, timeout=600)
    
    if response.status_code == 200:
        output_path = output_dir / f"{image_path.stem}.glb"
        with open(output_path, "wb") as f:
            f.write(response.content)
        print(f"  ✓ Saved to {output_path}")
    else:
        print(f"  ✗ Failed: {response.status_code}")
```

## Monitoring

### Check Server Status

```bash
# Simple health check
curl http://localhost:8002/health

# With pretty printing
curl -s http://localhost:8002/health | python -m json.tool
```

### Monitor GPU Usage

```bash
watch -n 1 nvidia-smi
```

## Troubleshooting

### Server won't start

```bash
# Check if port is in use
lsof -i :8002

# Use different port
python api_server.py --port 8003
```

### CUDA Out of Memory

1. Reduce resolution: Use 512 or 1024 instead of 1536
2. Reduce texture size: Use 1024 instead of 2048
3. Reduce decimation target: Use 100000 instead of 500000
4. Restart server to clear GPU memory

### Generation timeout

```python
# Increase timeout in Python client
response = requests.post(url, files=files, data=data, timeout=1200)  # 20 minutes
```

### Response is slow

- Use `generate_simple` endpoint for faster results
- Reduce `ss_steps`, `shape_steps`, and `tex_steps`
- Lower the resolution
- Process one image at a time

## Production Deployment

### Using Gunicorn

```bash
pip install gunicorn

gunicorn api_server:app \
  --workers 1 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8002 \
  --timeout 1200
```

### Using Docker

```dockerfile
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /app
COPY . .

RUN pip install fastapi uvicorn python-multipart loguru

EXPOSE 8002

CMD ["python", "api_server.py", "--host", "0.0.0.0", "--port", "8002"]
```

### Behind Nginx

```nginx
server {
    listen 80;
    server_name your-domain.com;
    
    client_max_body_size 100M;
    
    location / {
        proxy_pass http://localhost:8002;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 1200s;
    }
}
```

## API Response Examples

### Success Response

```
HTTP/1.1 200 OK
Content-Type: model/gltf-binary
Content-Disposition: attachment; filename=trellis2_3d_20260213_143052_seed42.glb
X-Seed-Used: 42
X-Resolution: 1024

[Binary GLB data]
```

### Error Response

```json
{
  "detail": "Generation failed: CUDA out of memory"
}
```

## License

Same as TRELLIS.2 project.

## Support

For issues or questions:
1. Check server logs for errors
2. Verify GPU memory availability
3. Test with smaller resolution first
4. Check the `/health` endpoint


