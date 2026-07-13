#!/usr/bin/env python3
"""
Upload generated .glb files to Supabase Storage
and update model_url in furniture_items table.

Usage:
  python upload.py                    # uploads all in ./output/
  python upload.py --file oslo.glb   # single file
"""

import argparse
import os
from pathlib import Path

from supabase import create_client


def load_env(path: Path) -> None:
    """Load KEY=VALUE pairs from .env into os.environ (no extra dependency)."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        # Don't override vars already set in the shell
        os.environ.setdefault(key, value)


# Load secrets from .env in the project root (never commit .env)
load_env(Path(__file__).parent / ".env")

SUPABASE_URL = os.environ.get("NEXT_PUBLIC_SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")

# Map filename stem → furniture item name in DB (must match mock-catalog.ts names)
NAME_MAP = {
    "bed": "Generated Bed",
    "generated-bed": "Generated Bed",
    "testing-bed2": "testing-bed2",
    "chair3": "Generated Chair",
    "testing-chair": "Generated Chair",
    "testing-chair2": "testing-chair2",
    "generated-chair": "Generated Chair",
    "closet": "Closet",
    "chair2_textured": "Mid-Way",
    "chair2": "Mid-Way",
    "chair": "Mid-Way",
    "oslo": "Oslo",
    "orion": "Orion",
    "ruffle": "Ruffle",
    "mid_way": "Mid-Way",
    "shine": "Shine",
    "audacious": "Audacious",
    "feather": "Feather",
    "dagger": "Dagger",
    "lils": "Lils",
    "aurora": "Aurora",
}

# Insert metadata when row does not exist yet (AI-generated catalog pieces)
GENERATED_ITEMS = {
    "Generated Bed": {
        "category": "Bed",
        "room": "Bedroom",
        "style_id": "industrial",
        "price": 115000,
        "budget_tier": "premium",
        "image_keyword": "wood bed teal bedding",
        "notes": "AI-generated from photo (InstantMesh)",
    },
    "Generated Chair": {
        "category": "Chair",
        "room": "Living Room, Bedroom",
        "style_id": "industrial",
        "price": 40000,
        "budget_tier": "comfortable",
        "image_keyword": "tan lounge chair",
        "notes": "AI-generated from photo (InstantMesh)",
    },
    "testing-chair2": {
        "category": "Chair",
        "room": "Living Room, Bedroom",
        "style_id": "industrial",
        "price": 40000,
        "budget_tier": "comfortable",
        "image_keyword": "testing chair generated from front view",
        "notes": "AI-generated test chair from photos/chair/view1_front.jpg (InstantMesh)",
    },
    "testing-bed2": {
        "category": "Bed",
        "room": "Bedroom",
        "style_id": "industrial",
        "price": 115000,
        "budget_tier": "premium",
        "image_keyword": "testing bed generated from cutout photo",
        "notes": "AI-generated test bed from photos/bed/bed1-removebg-preview.png (InstantMesh)",
    },
}


def resolve_glb_path(path: str) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    # Allow --file oslo.glb or --file oslo
    candidates = [
        Path("output") / path,
        Path("output") / f"{Path(path).stem}.glb",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"No .glb found for: {path}")


def upload_file(client, glb_path: str):
    path = resolve_glb_path(glb_path)
    stem = path.stem
    dest = f"models/{path.name}"

    print(f"  Uploading {dest}...")
    with open(path, "rb") as f:
        client.storage.from_("public").upload(
            path=dest,
            file=f,
            file_options={"content-type": "model/gltf-binary", "upsert": "true"},
        )

    public_url = client.storage.from_("public").get_public_url(dest)

    furniture_name = NAME_MAP.get(stem)
    if furniture_name:
        upsert_furniture_item(client, furniture_name, public_url)
        print(f"  ✓ {furniture_name} → {public_url}")
    else:
        print(f"  ✓ Uploaded but no DB mapping for '{stem}' — add to NAME_MAP")


def upsert_furniture_item(client, name: str, model_url: str) -> None:
    existing = (
        client.table("furniture_items")
        .select("id")
        .eq("name", name)
        .execute()
    )

    if existing.data:
        (
            client.table("furniture_items")
            .update({"model_url": model_url})
            .eq("name", name)
            .execute()
        )
        return

    meta = GENERATED_ITEMS.get(name)
    if not meta:
        print(f"  ! No row for '{name}' and no GENERATED_ITEMS metadata — skipped DB insert")
        return

    (
        client.table("furniture_items")
        .insert({"name": name, "model_url": model_url, **meta})
        .execute()
    )
    print(f"  + Inserted furniture_items row for {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, help="Single .glb file to upload")
    args = parser.parse_args()

    if not SUPABASE_URL or not SUPABASE_KEY:
        print("Set NEXT_PUBLIC_SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY env vars")
        return

    client = create_client(SUPABASE_URL, SUPABASE_KEY)

    if args.file:
        files = [args.file]
    else:
        files = sorted(Path("output").glob("*.glb"))
        if not files:
            print("No .glb files found in ./output/")
            return

    print(f"\nUploading {len(files)} file(s)...")
    for f in files:
        try:
            upload_file(client, str(f))
        except FileNotFoundError as e:
            print(f"  ✗ {e}")
        except Exception as e:
            print(f"  ✗ Failed {f}: {e}")

    print("\nDone. Refresh Roomia studio to see real models.")


if __name__ == "__main__":
    main()
