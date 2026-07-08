#!/usr/bin/env python3
"""
Test Zero123++ multiview generation on a furniture photo.

Zero123++ does NOT output a 3D mesh — it imagines 6 views from 1 photo.
InstantMesh already uses this (v1.2 + custom UNet) as step 1, then builds the mesh.

Usage:
  ./venv/bin/python test_zero123.py photos/bed.jpg
  ./venv/bin/python test_zero123.py output/bed.input.png
"""

import argparse
import sys
from pathlib import Path

import torch
from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).parent
INSTANTMESH = ROOT / "InstantMesh"


def load_pipeline(use_instantmesh_unet: bool, device: str):
    """Load Zero123++ v1.2 with optional InstantMesh white-background UNet."""
    pipeline = DiffusionPipeline.from_pretrained(
        "sudo-ai/zero123plus-v1.2",
        custom_pipeline=str(INSTANTMESH / "zero123plus"),
        torch_dtype=torch.float16,
    )
    pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(
        pipeline.scheduler.config, timestep_spacing="trailing"
    )

    if use_instantmesh_unet:
        ckpt = INSTANTMESH / "ckpts" / "diffusion_pytorch_model.bin"
        if not ckpt.is_file():
            ckpt = Path(
                hf_hub_download(
                    repo_id="TencentARC/InstantMesh",
                    filename="diffusion_pytorch_model.bin",
                    repo_type="model",
                )
            )
        state_dict = torch.load(ckpt, map_location="cpu")
        pipeline.unet.load_state_dict(state_dict, strict=True)
        label = "InstantMesh UNet (same as generate.py step 1)"
    else:
        label = "base Zero123++ (no InstantMesh UNet)"

    pipeline = pipeline.to(device)
    return pipeline, label


def main():
    parser = argparse.ArgumentParser(description="Test Zero123++ multiview on one image")
    parser.add_argument("image", type=str, help="Input photo (bed.jpg or bed.input.png)")
    parser.add_argument("--steps", type=int, default=75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--both", action="store_true", help="Run base + InstantMesh UNet")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"Error: not found: {image_path}")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("Warning: CUDA not available, this will be slow.")

    img = Image.open(image_path).convert("RGBA")
    stem = image_path.stem.replace(".input", "")
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)

    runs = [(True, f"{stem}_zero123_instantmesh.png")]
    if args.both:
        runs = [
            (False, f"{stem}_zero123_base.png"),
            (True, f"{stem}_zero123_instantmesh.png"),
        ]

    print(f"\nInput: {image_path} ({img.size[0]}x{img.size[1]})")
    print("Zero123++ outputs a 6-view grid (960x640). InstantMesh turns that into a mesh.\n")

    for use_unet, out_name in runs:
        print(f"{'─' * 50}")
        pipeline, label = load_pipeline(use_unet, device)
        print(f"  Mode: {label}")
        print(f"  Steps: {args.steps}")

        generator = torch.Generator(device=device).manual_seed(args.seed)
        with torch.inference_mode():
            result = pipeline(
                img,
                num_inference_steps=args.steps,
                generator=generator,
            ).images[0]

        out_path = out_dir / out_name
        result.save(out_path)
        print(f"  ✓ Saved: {out_path}")
        del pipeline
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"\n{'=' * 50}")
    print("Open the PNG — 6 synthetic views around your object.")
    print("If these look bad, the 3D mesh will too (InstantMesh starts from this).")
    print("If these look good, the bottleneck is mesh/texture reconstruction, not Zero123++.")
    print(f"Cloned repo (reference): {ROOT / 'external 3d repo' / 'zero123plus'}\n")


if __name__ == "__main__":
    main()
