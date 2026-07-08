#!/usr/bin/env python3
"""
Process all furniture items in one shot.
Edit FURNITURE list below then run: python batch.py

Image paths:
  - Single file or list of files for AI modes (instantmesh / triposr)
  - Folder path for meshroom (uses every .jpg/.png inside, sorted by name)
"""

import os
import subprocess
import sys

# ── Edit this list ──────────────────────────────────────────────────────────
# Format: (output_name, width_m, depth_m, height_m, image_paths, model)
# Dimensions in metres (cm / 100).
#
# Photogrammetry: drop 3–4 photos into photos/bed/ and photos/chair/
#   Photo 1: front (45° angle)
#   Photo 2: side (45° from other side)
#   Photo 3: top-down or back
#   Photo 4: optional extra angle
#   Plain background, even light, object fills 70–80% of frame.
FURNITURE = [
    # Bed — 110cm W × 200cm D × 105cm H (photogrammetry when photos/bed/ is ready)
    (
        "bed",
        1.10,
        2.00,
        1.05,
        ["photos/bed"],
        "meshroom",
    ),
    # Chair 3 — 45cm W × 45cm D × 80cm H
    (
        "chair3",
        0.45,
        0.45,
        0.80,
        ["photos/chair"],
        "meshroom",
    ),
    # Closet — keep on InstantMesh until you cover the mirror and shoot 3–4 views
    # (
    #     "closet",
    #     2.40,
    #     0.70,
    #     2.20,
    #     [
    #         "photos/IMG_7256.jpg",
    #         "photos/IMG_7255.jpg",
    #         "photos/IMG_7257.jpg",
    #     ],
    #     "instantmesh",
    # ),
]
# ────────────────────────────────────────────────────────────────────────────


def run(item):
    name, w, d, h, images, model = item
    print(f"\n{'─' * 50}")
    print(f"Processing: {name}")

    missing = []
    for p in images:
        if os.path.isdir(p):
            continue
        if not os.path.isfile(p):
            missing.append(p)
    if missing:
        print(f"✗ Skipping {name} - missing images: {', '.join(missing)}")
        return

    if model == "meshroom":
        path = images[0]
        if os.path.isdir(path):
            count = len(
                [
                    f
                    for f in os.listdir(path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                ]
            )
            if count < 3:
                print(
                    f"✗ Skipping {name} - need at least 3 photos in {path} (found {count})"
                )
                return

    cmd = [
        sys.executable,
        "generate.py",
        "--model",
        model,
        "--width",
        str(w),
        "--depth",
        str(d),
        "--height",
        str(h),
        "--output",
        f"output/{name}.glb",
        "--images",
        *images,
    ]

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"✗ Failed: {name}")
    else:
        print(f"✓ Generated: output/{name}.glb")


if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    for item in FURNITURE:
        run(item)
    print(f"\n{'=' * 50}")
    print("All done. Files in ./output/")
    print("Next: python upload.py")
