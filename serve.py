import gc
import os
import argparse
import asyncio
from io import BytesIO
from time import time
from PIL import Image
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import torch
import uvicorn
from loguru import logger
from fastapi import FastAPI, UploadFile, File, APIRouter, Form
from fastapi.responses import Response, StreamingResponse
from starlette.datastructures import State

import o_voxel
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from modules.image_edit import QwenEditModule
from modules.upscale import upscale
from modules.analyze_image import ImageAnalyzer
from fastapi import HTTPException
from datetime import datetime
import io
import numpy as np
from configs.settings import settings

MAX_SEED = np.iinfo(np.int32).max
def get_args() -> argparse.Namespace:
    """ Function for getting arguments """
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10006)
    return parser.parse_args()


def clean_vram() -> None:
    """ Function for cleaning VRAM. """
    gc.collect()
    torch.cuda.empty_cache()


executor = ThreadPoolExecutor(max_workers=1)


class MyFastAPI(FastAPI):
    state: State
    router: APIRouter
    version: str

COMPLEXITY_STEPS_MAP = {
    "low": 12,
    "medium": 12,
    "high": 12,
}

@asynccontextmanager
async def lifespan(app: MyFastAPI) -> AsyncIterator[None]:
    # logger.info("Loading Trellis 2 generator models ...")
    try:
        app.state.trellis_generator = Trellis2ImageTo3DPipeline.from_pretrained(settings.trellis_model_id)
        app.state.trellis_generator.to("cuda")

    except Exception as e:
        logger.exception(f"Exception during Trellis model loading: {e}")
        raise SystemExit("Trellis model failed to load → exiting server")

    # Initialize Qwen Edit Module (required for image editing)
    try:
        logger.info("Loading Qwen Edit model ...")
        app.state.qwen_edit = QwenEditModule(settings)
        await app.state.qwen_edit.startup()
    except Exception as e:
        logger.exception(f"Exception during Qwen model loading: {e}")
        raise SystemExit("Qwen model failed to load → exiting server")

    # # Warmup with real image to pre-allocate GPU memory
    # logger.info("Warming up pipeline...")
    # try:
    #     warmup_image_path = os.path.join(os.path.dirname(__file__), "warmup_image.png")
    #     warmup_image = Image.open(warmup_image_path)
    #     _ = generation_block(warmup_image, seed=42)
    #     clean_vram()
    #     logger.info("Warmup complete.")
    # except Exception as e:
    #     logger.warning(f"Warmup failed (non-critical): {e}")
    #     clean_vram()

    yield

    # Cleanup
    # if app.state.qwen_edit is not None:
    #     await app.state.qwen_edit.shutdown()


app = MyFastAPI(title="404 Base Miner Service", version="0.0.0")
app.router.lifespan_context = lifespan


@app.post("/generate")
async def generate_3d(
    prompt_image_file: UploadFile = File(..., description="Input image (PNG/JPG with alpha channel preferred)"),
    seed: int = Form(default=-1, description="Random seed (-1 for random)"),
    resolution: str = Form(default="1024", description="Generation resolution: 512, 1024, or 1536"),
    decimation_target: int = Form(default=500000, description="Target face count for mesh decimation"),
    texture_size: int = Form(default=2048, description="Texture resolution (1024, 2048, or 4096)"),
    
    # Sparse Structure params
    ss_steps: int = Form(default=24, description="Sparse structure sampling steps"),
    ss_guidance_strength: float = Form(default=7.5, description="Sparse structure guidance strength"),
    ss_guidance_rescale: float = Form(default=0.7, description="Sparse structure guidance rescale"),
    ss_rescale_t: float = Form(default=5.0, description="Sparse structure rescale t"),
    
    # Shape params
    shape_steps: int = Form(default=24, description="Shape sampling steps"),
    shape_guidance_strength: float = Form(default=7.5, description="Shape guidance strength"),
    shape_guidance_rescale: float = Form(default=0.5, description="Shape guidance rescale"),
    shape_rescale_t: float = Form(default=3.0, description="Shape rescale t"),
    
    # Texture params
    tex_steps: int = Form(default=24, description="Texture sampling steps"),
    tex_guidance_strength: float = Form(default=10.0, description="Texture guidance strength"),
    tex_guidance_rescale: float = Form(default=0.7, description="Texture guidance rescale"),
    tex_rescale_t: float = Form(default=3.0, description="Texture rescale t"),
    
    # Advanced mesh processing
    remesh: bool = Form(default=True, description="Enable remeshing"),
    remesh_band: int = Form(default=1, description="Remesh band size"),
    remesh_project: int = Form(default=0, description="Remesh project iterations"),
):
    """
    Generate a 3D model from an input image.
    
    Returns a GLB file that can be viewed in 3D viewers or game engines.
    """
    edit_prompt = "Show this object in  isometric diorama view and make sure it is fully visible. Turn background neutral solid color contrasting with an object. Make image lighter. Delete background details. Delete watermarks. Keep object colors. Sharpen image details"


    t_start = time()
    image_bytes = await prompt_image_file.read()
    image = Image.open(io.BytesIO(image_bytes))
        
    # # Step 1: Edit image using Qwen
    logger.info("Editing image with Qwen...")
    edited_image = app.state.qwen_edit.edit_image(
        prompt_image=image,
        seed=seed,
        prompt=edit_prompt
    )

    edited_image.save("edited_image.png")
    clean_vram()

    if app.state.trellis_generator is None:
        raise HTTPException(status_code=503, detail="Pipeline not loaded")
    
    # Validate inputs
    if resolution not in ["512", "1024", "1536"]:
        raise HTTPException(status_code=400, detail="Resolution must be 512, 1024, or 1536")
    
    if texture_size not in [1024, 2048, 4096]:
        raise HTTPException(status_code=400, detail="Texture size must be 1024, 2048, or 4096")
    
    # Generate seed
    if seed == -1:
        seed = np.random.randint(0, MAX_SEED)
    
    logger.info(f"Starting generation with seed={seed}, resolution={resolution}")
    
    try:
        # Read and preprocess image
        logger.info("Reading and preprocessing image...")
      
        # Preprocess image
        processed_image = app.state.trellis_generator.preprocess_image(edited_image)
        logger.info(f"Image preprocessed: {processed_image.size}")
        
        # Run the pipeline
        logger.info("Running TRELLIS.2 pipeline...")
        outputs, latents = app.state.trellis_generator.run(
            processed_image,
            seed=seed,
            preprocess_image=False,
            sparse_structure_sampler_params={
                "steps": ss_steps,
                "guidance_strength": ss_guidance_strength,
                "guidance_rescale": ss_guidance_rescale,
                "rescale_t": ss_rescale_t,
            },
            shape_slat_sampler_params={
                "steps": shape_steps,
                "guidance_strength": shape_guidance_strength,
                "guidance_rescale": shape_guidance_rescale,
                "rescale_t": shape_rescale_t,
            },
            tex_slat_sampler_params={
                "steps": tex_steps,
                "guidance_strength": tex_guidance_strength,
                "guidance_rescale": tex_guidance_rescale,
                "rescale_t": tex_rescale_t,
            },
            pipeline_type={
                "512": "512",
                "1024": "1024_cascade",
                "1536": "1536_cascade",
            }[resolution],
            return_latent=True,
        )
        
        shape_slat, tex_slat, res = latents
        mesh = outputs[0]
        logger.info("Mesh generation completed")
        
        # Simplify mesh (nvdiffrast limit)
        logger.info("Simplifying mesh...")
        mesh.simplify(16777216)
        
        # Extract GLB
        logger.info("Converting to GLB format...")
       
        
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=app.state.trellis_generator.pbr_attr_layout,  # Use pipeline's layout
            grid_size=res,  # Use res from latents
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=decimation_target,  # Use user input!
            texture_size=texture_size,            # Use user input!
            remesh=remesh,                        # Use user input!
            remesh_band=remesh_band,              # Add missing param
            remesh_project=remesh_project,        # Add missing param
        )
        
        # Export to BytesIO buffer
        logger.info("Exporting GLB...")
        buffer = io.BytesIO()
        glb.export(buffer, extension_webp=True, file_type="glb")
        buffer_size = len(buffer.getvalue())
        buffer.seek(0)
        
        # Clean up GPU memory
        clean_vram()
        
        logger.info(f"✓ Generation completed successfully (Size: {buffer_size / 1024 / 1024:.2f} MB)")
        
        # Generate filename
        now = datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        filename = f"trellis2_3d_{timestamp}_seed{seed}.glb"
        
        # Stream response in chunks
        async def generate_chunks():
            chunk_size = 1024 * 1024  # 1 MB chunks
            while chunk := buffer.read(chunk_size):
                yield chunk
        
        # Return streaming response
        return StreamingResponse(
            generate_chunks(),
            media_type="application/octet-stream",
            headers={
                "Content-Length": str(buffer_size),
                "Content-Disposition": f"attachment; filename={filename}",
                "X-Seed-Used": str(seed),
                "X-Resolution": resolution,
            }
        )
        
    except Exception as e:
        logger.exception(f"Generation failed: {e}")
        clean_vram()
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@app.get("/version", response_model=str)
async def version() -> str:
    """ Returns current endpoint version."""
    return app.version


@app.get("/health")
def health_check() -> dict[str, str]:
    """ Return if the server is alive """
    return {"status": "healthy"}


if __name__ == "__main__":
    args: argparse.Namespace = get_args()
    uvicorn.run(app, host=args.host, port=args.port, reload=False)