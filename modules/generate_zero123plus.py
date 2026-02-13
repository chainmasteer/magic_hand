#!/usr/bin/env python3
"""
Generate multi-view images using Zero123++ v1.2.
  Model: sudo-ai/zero123plus-v1.2

Zero123++ outputs 6 fixed views in a single 3x2 grid (each 320x320):
  Azimuth (relative to input):  30°, 90°, 150°, 210°, 270°, 330°
  Elevation (absolute):         20°, -10°, 20°, -10°, 20°, -10°

Quality settings (for better view consistency):
  - num_inference_steps: 75 (higher = better quality, slower)
  - guidance_scale: 4.0 (3-5 recommended for view consistency)
  - seed: 42 (fixed seed for reproducibility)
"""

import os
import sys
import torch
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
pipeline = None


def load_model():
    global pipeline
    if pipeline is not None:
        return pipeline

    print("Loading Zero123++ v1.2 …")
    print("(first run downloads ~4 GB – subsequent runs use cache)\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    pipeline = DiffusionPipeline.from_pretrained(
        "sudo-ai/zero123plus-v1.2",
        custom_pipeline="sudo-ai/zero123plus-pipeline",
        torch_dtype=torch.float16,
    )

    pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(
        pipeline.scheduler.config, timestep_spacing="trailing"
    )

    pipeline.to(device)
    print("Model loaded.\n")
    return pipeline


# ---------------------------------------------------------------------------
# View labels for the 6 output slots (3 cols x 2 rows)
# ---------------------------------------------------------------------------
VIEW_LABELS = [
    ("Front-Right (30°, 20°)",  0, 0),
    ("Right (90°, -10°)",       0, 1),
    ("Back-Right (150°, 20°)",  0, 2),
    ("Back-Left (210°, -10°)",  1, 0),
    ("Left (270°, 20°)",        1, 1),
    ("Front-Left (330°, -10°)", 1, 2),
]

TILE_SIZE = 320  # each view is 320x320 in the output grid


VIEW_NAMES = [
    "front_right", "right", "back_right",
    "back_left", "left", "front_left",
]


def split_views(grid_image: Image.Image) -> list[Image.Image]:
    """Split the 960x640 output grid into 6 individual 320x320 views."""
    views = []
    for row in range(3):
        for col in range(2):
            box = (col * TILE_SIZE, row * TILE_SIZE,
                   (col + 1) * TILE_SIZE, (row + 1) * TILE_SIZE)
            views.append(grid_image.crop(box))
    return views


def generate_views_from_image(
    image: Image.Image, 
    num_inference_steps: int = 75,
    guidance_scale: float = 4.0,
    seed: int = None
) -> dict[str, Image.Image]:
    """Generate 6 multi-view images from a PIL Image.

    Args:
        image: Input PIL Image
        num_inference_steps: Number of diffusion steps (higher = better quality, 50-75 recommended)
        guidance_scale: Guidance scale (3-5 recommended for Zero123++, higher = more faithful to input)
        seed: Random seed for reproducibility (None = random)

    Returns a dict mapping view name to PIL Image:
        front_right, right, back_right, back_left, left, front_left
    """
    pipe = load_model()

    # Prepare input: must be square, >=320x320
    img = image.convert("RGB")
    w, h = img.size
    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
    if img.size[0] < 320:
        img = img.resize((320, 320), Image.LANCZOS)

    # Set seed for reproducibility
    generator = None
    if seed is not None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=device).manual_seed(seed)

    with torch.inference_mode():
        grid = pipe(
            img, 
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator
        ).images[0]

    views = split_views(grid)
    # Upscale each view from 320x320 to 1024x1024
    views = [v.resize((1024, 1024), Image.LANCZOS) for v in views]
    return dict(zip(VIEW_NAMES, views))


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------
def generate_views(
    image_path: str, 
    save_output: bool = True, 
    num_inference_steps: int = 75,
    guidance_scale: float = 4.0,
    seed: int = None
):
    """
    Generate multi-view images with improved quality settings.
    
    Args:
        image_path: Path to input image
        save_output: Whether to save outputs to disk
        num_inference_steps: Number of diffusion steps (50-75 recommended)
        guidance_scale: Guidance scale (3-5 recommended)
        seed: Random seed for reproducibility
    """
    pipe = load_model()

    output_dir = "output_zero123"
    if save_output:
        os.makedirs(output_dir, exist_ok=True)

    # Load and prepare input (must be square, >=320x320 recommended)
    original_img = Image.open(image_path).convert("RGB")
    w, h = original_img.size
    # Make square by center-cropping
    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        original_img = original_img.crop((left, top, left + side, top + side))
    # Resize to 320x320 if smaller
    if original_img.size[0] < 320:
        original_img = original_img.resize((320, 320), Image.LANCZOS)

    print(f"Input image : {image_path}  ({original_img.size[0]}x{original_img.size[1]})")
    print(f"Running inference:")
    print(f"  - Steps: {num_inference_steps}")
    print(f"  - Guidance scale: {guidance_scale}")
    print(f"  - Seed: {seed if seed is not None else 'random'}\n")

    # Set seed for reproducibility
    generator = None
    if seed is not None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=device).manual_seed(seed)

    with torch.inference_mode():
        result = pipe(
            original_img, 
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator
        ).images[0]

    # Save the raw 3x2 grid
    if save_output:
        raw_path = os.path.join(output_dir, "raw_grid.png")
        result.save(raw_path)
        print(f"Saved raw grid -> {raw_path}")

    # Split into 6 individual views
    views = split_views(result)

    view_names = [
        "front_right", "right", "back_right",
        "back_left", "left", "front_left",
    ]
    for name, view in zip(view_names, views):
        if save_output:
            p = os.path.join(output_dir, f"{name}.png")
            view.save(p)
            print(f"Saved {name} -> {p}")

    # ---- Build display grid -------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle("Zero123++ Multi-View Output", fontsize=16, fontweight="bold")

    # Original
    axes[0, 0].imshow(original_img)
    axes[0, 0].set_title("Original", fontsize=12)
    axes[0, 0].axis("off")

    # 6 views in order
    positions = [
        (0, 1), (0, 2), (0, 3),
        (1, 1), (1, 2), (1, 3),
    ]
    labels = [
        "Front-Right\n30° az, 20° el",
        "Right\n90° az, -10° el",
        "Back-Right\n150° az, 20° el",
        "Back-Left\n210° az, -10° el",
        "Left\n270° az, 20° el",
        "Front-Left\n330° az, -10° el",
    ]
    for (r, c), label, view in zip(positions, labels, views):
        axes[r, c].imshow(view)
        axes[r, c].set_title(label, fontsize=10)
        axes[r, c].axis("off")

    axes[1, 0].axis("off")  # empty cell
    plt.tight_layout()

    if save_output:
        combined = os.path.join(output_dir, "combined_views.png")
        plt.savefig(combined, dpi=150, bbox_inches="tight")
        print(f"\nSaved combined grid -> {combined}")

    plt.close(fig)
    return views


def main():
    print("=" * 60)
    print("  Zero123++ Multi-View Generator")
    print("  Model: sudo-ai/zero123plus-v1.2")
    print("=" * 60, "\n")

    # Accept image path as command-line argument
    if len(sys.argv) > 1:
        input_image = sys.argv[1]
    else:
        images_dir = "images"
        if not os.path.isdir(images_dir):
            print(f"Usage: python {sys.argv[0]} <image_path>")
            print(f"   or: place images in '{images_dir}/' directory")
            return

        image_files = sorted(
            f for f in os.listdir(images_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))
        )
        if not image_files:
            print(f"No images found in '{images_dir}/'.")
            return

        input_image = os.path.join(images_dir, image_files[0])

    if not os.path.isfile(input_image):
        print(f"File not found: {input_image}")
        return

    # Use improved quality settings
    views = generate_views(
        input_image, 
        save_output=True,
        num_inference_steps=75,  # Higher steps = better quality (50-75 recommended)
        guidance_scale=4.0,       # 3-5 recommended for consistency
        seed=42                   # Fixed seed for reproducibility (use None for random)
    )

    print("\n" + "=" * 60)
    print(f"  Done – generated {len(views)} views.")
    print("=" * 60)


if __name__ == "__main__":
    main()
