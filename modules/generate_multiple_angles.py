#!/usr/bin/env python3
"""
Generate multiple angle views using:
  Base model:  Qwen/Qwen-Image-Edit-2511
  LoRA:        fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA

Produces front, left, right, and back views of an object from a single input image.
"""

import os
import sys
import traceback
import torch
from PIL import Image
import matplotlib

matplotlib.use("Agg")  # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
from diffusers import QwenImageEditPlusPipeline


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
pipeline = None


def load_model():
    global pipeline
    if pipeline is not None:
        return pipeline

    print("Loading Qwen-Image-Edit-2511 base model …")
    print("(first run downloads ~20 GB – subsequent runs use cache)\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Device: {device}  |  dtype: {dtype}\n")

    pipe = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        torch_dtype=dtype,
    )
    print("Base model loaded.\n")

    # Load the multi-angle LoRA
    print("Loading fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA …")
    pipe.load_lora_weights(
        "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA",
        adapter_name="multi_angle",
    )
    print("LoRA loaded successfully.\n")

    pipe.to(device)
    pipe.set_progress_bar_config(disable=None)

    pipeline = pipe
    return pipeline


# ---------------------------------------------------------------------------
# Angle generation
# ---------------------------------------------------------------------------
# Prompt format from the LoRA card:
#   <sks> [azimuth] [elevation] [distance]
ANGLE_PROMPTS = {
    "front": "<sks> front view eye-level shot medium shot",
    "left":  "<sks> left side view eye-level shot medium shot",
    "right": "<sks> right side view eye-level shot medium shot",
    "back":  "<sks> back view eye-level shot medium shot",
}


def generate_angle_view(image: Image.Image, angle: str) -> Image.Image:
    """Generate a single angle view."""
    pipe = load_model()
    prompt = ANGLE_PROMPTS[angle]
    print(f"  [{angle:>5}]  prompt: {prompt}")

    with torch.inference_mode():
        result = pipe(
            image=[image],
            prompt=prompt,
            negative_prompt=" ",
            generator=torch.manual_seed(42),
            num_inference_steps=12,
            true_cfg_scale=1.0,
            num_images_per_prompt=1,
        )

    return result.images[0]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def show_multiple_angles(image_path: str, save_output: bool = True):
    angles = ["front", "left", "right", "back"]
    images = {}

    output_dir = "output_angles"
    if save_output:
        os.makedirs(output_dir, exist_ok=True)

    original_img = Image.open(image_path).convert("RGB")
    print(f"Input image : {image_path}  ({original_img.size[0]}x{original_img.size[1]})\n")

    for angle in angles:
        print(f"Generating {angle} view …")
        try:
            img = generate_angle_view(original_img, angle)
            images[angle] = img
            if save_output:
                out = os.path.join(output_dir, f"{angle}_view.png")
                img.save(out)
                print(f"  -> saved {out}\n")
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            print()
            images[angle] = Image.new("RGB", (512, 512), color="gray")

    # ---- Build grid --------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Multiple Angle Views", fontsize=16, fontweight="bold")

    panels = [
        (0, 0, "Original",    original_img),
        (0, 1, "Front View",  images["front"]),
        (0, 2, "Right View",  images["right"]),
        (1, 0, "Left View",   images["left"]),
        (1, 1, "Back View",   images["back"]),
    ]
    for r, c, title, img in panels:
        axes[r, c].imshow(img)
        axes[r, c].set_title(title, fontsize=14)
        axes[r, c].axis("off")

    axes[1, 2].axis("off")  # empty cell
    plt.tight_layout()

    if save_output:
        combined = os.path.join(output_dir, "combined_views.png")
        plt.savefig(combined, dpi=150, bbox_inches="tight")
        print(f"Saved combined grid -> {combined}")

    plt.close(fig)
    return images


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  Multi-Angle View Generator")
    print("  Base : Qwen/Qwen-Image-Edit-2511")
    print("  LoRA : fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA")
    print("=" * 60, "\n")

    # Accept image path as command-line argument
    if len(sys.argv) > 1:
        input_image = sys.argv[1]
    else:
        # Fall back to first image in images/ directory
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

    images = show_multiple_angles(input_image, save_output=True)

    print("\n" + "=" * 60)
    print(f"  Done – generated {len(images)} angle views.")
    print("=" * 60)


if __name__ == "__main__":
    main()
