import torch
from diffusers import DiffusionPipeline
from diffusers.utils import load_image
from PIL import Image

pipe = None

def load_model():
    global pipe
    if pipe is not None:
        return pipe

    print("Loading Qwen-Image-Edit-2511 base model …")
    print("(first run downloads ~20 GB – subsequent runs use cache)\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Device: {device}  |  dtype: {dtype}\n")

    pipe = DiffusionPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        dtype=torch.bfloat16,
        device_map="cuda"
    )
    
    pipe.load_lora_weights("prithivMLmods/Qwen-Image-Edit-2511-Unblur-Upscale")
    return pipe

def upscale(image: Image.Image) -> Image.Image:
    prompt = "unblur and upscale"
    pipe = load_model()
    return pipe(
            image=image, 
            prompt=prompt, 
            num_inference_steps=12,
            true_cfg_scale=1.0,
            num_images_per_prompt=1,
    ).images[0]
