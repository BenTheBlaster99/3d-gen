#!/usr/bin/env python3
from __future__ import annotations
"""
Roomia 3D Furniture Generator

Local reconstruction modes:
  triposr     Single-image AI reconstruction. Good for small/simple items.
  instantmesh Single-image AI reconstruction with synthetic multiviews.
              Requires ./InstantMesh to be installed locally.
  meshroom    Multi-photo photogrammetry (3–4 real photos). Requires ./Meshroom
              (run ./install_meshroom.sh). Uses ALL images — no AI guessing.

Usage:
  # AI (one photo)
  python generate.py --model instantmesh --images photos/bed.jpg ...

  # Photogrammetry (3–4 photos in a folder)
  python generate.py --model meshroom --images photos/bed/ ...
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# ── Image cleaning / model-specific preparation ───────────────────────────────

_REMBG_SESSION = None

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".JPG", ".JPEG", ".PNG", ".WEBP"}


def _with_project_pythonpath(env: dict[str, str]) -> dict[str, str]:
    """Let subprocesses use the copied venv site-packages when venv/bin/python is broken."""
    site_packages = Path(__file__).parent / "venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if site_packages.is_dir():
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{site_packages}:{existing}" if existing else str(site_packages)
    return env


def resolve_image_paths(paths: list[str]) -> list[str]:
    """Expand directories to sorted image files; accept individual paths too."""
    resolved: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files = sorted(
                f for f in path.iterdir()
                if f.is_file() and f.suffix in _IMAGE_EXTENSIONS
            )
            if not files:
                raise FileNotFoundError(f"No images in directory: {path}")
            for f in files:
                key = str(f.resolve())
                if key not in seen:
                    seen.add(key)
                    resolved.append(key)
        elif path.is_file():
            key = str(path.resolve())
            if key not in seen:
                seen.add(key)
                resolved.append(key)
        else:
            raise FileNotFoundError(f"Image not found: {path}")
    return resolved


def _get_rembg_session() -> object:
    """Reuse one rembg session; prefer birefnet for cleaner furniture edges."""
    global _REMBG_SESSION
    if _REMBG_SESSION is not None:
        return _REMBG_SESSION

    from rembg import new_session

    for model in ("isnet-general-use", "birefnet-general", "u2net"):
        try:
            _REMBG_SESSION = new_session(model)
            print(f"  rembg model: {model}")
            return _REMBG_SESSION
        except Exception:
            continue
    raise RuntimeError("Could not load any rembg model")


def _resize_foreground(image: Image.Image, ratio: float = 0.85) -> Image.Image:
    """Match InstantMesh upstream prep: object occupies `ratio` of the square frame."""
    arr = np.array(image.convert("RGBA"))
    alpha = np.where(arr[..., 3] > 0)
    if alpha[0].size == 0:
        return image.convert("RGBA")

    y1, y2, x1, x2 = alpha[0].min(), alpha[0].max(), alpha[1].min(), alpha[1].max()
    fg = arr[y1 : y2 + 1, x1 : x2 + 1]
    size = max(fg.shape[0], fg.shape[1])
    ph0, pw0 = (size - fg.shape[0]) // 2, (size - fg.shape[1]) // 2
    ph1, pw1 = size - fg.shape[0] - ph0, size - fg.shape[1] - pw0
    square = np.pad(
        fg,
        ((ph0, ph1), (pw0, pw1), (0, 0)),
        mode="constant",
        constant_values=0,
    )

    new_size = max(int(size / ratio), size)
    ph0 = pw0 = (new_size - size) // 2
    ph1 = pw1 = new_size - size - ph0
    framed = np.pad(
        square,
        ((ph0, ph1), (pw0, pw1), (0, 0)),
        mode="constant",
        constant_values=0,
    )
    return Image.fromarray(framed)


def clean_and_prepare_image(
    image_path: str,
    model_type: str,
    remove_bg: bool = True,
    input_size: int = 768,
) -> Image.Image:
    """Create the exact image that the selected reconstruction model should see."""
    img = Image.open(image_path).convert("RGBA")

    if remove_bg:
        print(f"  Removing background from {Path(image_path).name}...")
        from rembg import remove

        removed = remove(img, session=_get_rembg_session())
    else:
        print("  Skipping background removal")
        removed = img

    # Crop to alpha bounds; trim stray wall/floor fragments.
    bbox = removed.getbbox()
    if bbox:
        pad = 20
        w, h = removed.size
        x1 = max(0, bbox[0] - pad)
        y1 = max(0, bbox[1] - pad)
        x2 = min(w, bbox[2] + pad)
        y2 = min(h, bbox[3] + pad)
        removed = removed.crop((x1, y1, x2, y2))
    else:
        print("  Warning: no foreground bounding box found; using the full image")

    if model_type == "triposr":
        sys.path.insert(0, str(Path(__file__).parent / "TripoSR"))
        from tsr.utils import resize_foreground

        prepared = resize_foreground(removed.convert("RGBA"), 0.85)
        arr = np.array(prepared).astype(np.float32) / 255.0
        rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
        return Image.fromarray((rgb * 255.0).astype(np.uint8))

    # InstantMesh expects the same framing as its own run.py (85% foreground).
    prepared = _resize_foreground(removed, 0.85)
    max_side = max(prepared.size)
    if input_size and max_side > input_size:
        scale = input_size / max_side
        prepared = prepared.resize(
            (int(prepared.width * scale), int(prepared.height * scale)),
            Image.LANCZOS,
        )
    return prepared


# ── TripoSR inference ─────────────────────────────────────────────────────────

def run_triposr(image: Image.Image, resolution: int = 256, device: str = "cuda"):
    import torch

    sys.path.insert(0, str(Path(__file__).parent / "TripoSR"))
    from tsr.system import TSR

    if device.startswith("cuda") and not torch.cuda.is_available():
        print("  CUDA not available, falling back to cpu")
        device = "cpu"

    print("  Loading TripoSR model (first run downloads ~2GB)...")
    model = TSR.from_pretrained(
        "stabilityai/TripoSR",
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(8192)
    model.to(device)

    print(f"  Running inference on {device}...")
    with torch.no_grad():
        scene_codes = model([image], device=device)

    print(f"  Extracting mesh at resolution {resolution}...")
    # has_vertex_color=True — TripoSR returns a trimesh.Trimesh
    meshes = model.extract_mesh(
        scene_codes,
        True,
        resolution=resolution,
        threshold=25.0,
    )

    mesh = meshes[0]

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return mesh


# ── InstantMesh inference ─────────────────────────────────────────────────────

INSTANTMESH_QUALITY = {
    # (config, default views). 4 views is safer on 12 GB; use --views 6 on bigger GPUs.
    "low": ("instant-mesh-lowvram.yaml", 4),
    "medium": ("instant-mesh-medium.yaml", 4),
    "base": ("instant-mesh-base.yaml", 4),
    "large": ("instant-mesh-large.yaml", 6),
}


def _vram_gb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def _find_mesh_output(output_dir: Path) -> Path:
    """Pick the textured OBJ+MTL+PNG bundle InstantMesh wrote."""
    obj_files = list(output_dir.rglob("*.obj"))
    if not obj_files:
        for suffix in ("*.glb", "*.ply"):
            found = list(output_dir.rglob(suffix))
            if found:
                return max(found, key=lambda p: p.stat().st_mtime)
        raise RuntimeError("InstantMesh produced no mesh output")

    def score(path: Path) -> tuple:
        textured = path.with_suffix(".mtl").is_file() and path.with_name(f"{path.stem}.png").is_file()
        return (textured, path.stat().st_mtime)

    return max(obj_files, key=score)


def _patch_config(src_config: Path, work_dir: Path, texture_resolution: int) -> Path:
    """Write a copy of the InstantMesh config with a higher texture resolution.

    The temp name must still start with 'instant-mesh' so run.py keeps
    FlexiCubes enabled and writes to the expected output subdirectory.
    """
    import re

    text = src_config.read_text()
    if "texture_resolution" in text:
        text = re.sub(r"texture_resolution:\s*\d+", f"texture_resolution: {texture_resolution}", text)
    else:
        text = text.rstrip() + f"\n  texture_resolution: {texture_resolution}\n"

    patched = work_dir / f"{src_config.stem}-hq.yaml"
    patched.write_text(text)
    return patched


def run_instantmesh(
    image: Image.Image,
    device: str = "cuda",
    quality: str = "medium",
    export_texmap: bool = True,
    num_views: int | None = None,
    texture_resolution: int = 1536,
    diffusion_steps: int = 75,
    normal_matting: bool = True,
):
    import subprocess
    import shutil

    if quality not in INSTANTMESH_QUALITY:
        raise ValueError(f"Unknown InstantMesh quality: {quality}")

    config_name, default_views = INSTANTMESH_QUALITY[quality]
    if num_views is None:
        num_views = default_views
    if num_views not in (4, 6):
        raise ValueError("num_views must be 4 or 6")

    instantmesh_dir = Path(__file__).parent / "InstantMesh"
    run_py = instantmesh_dir / "run.py"
    config = instantmesh_dir / "configs" / config_name

    if not run_py.is_file():
        raise RuntimeError(
            "InstantMesh is not installed. Clone it into ./InstantMesh first:\n"
            "  git clone https://github.com/TencentARC/InstantMesh.git"
        )
    if not config.is_file():
        raise RuntimeError(f"InstantMesh config not found: {config}")

    work_dir = Path("tmp_instantmesh")
    output_dir = work_dir / "output"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    work_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    input_path = work_dir / "input.png"
    image.save(input_path)

    # Bake the texture at a higher resolution than the shipped configs (1024).
    run_config = config
    if export_texmap and texture_resolution and texture_resolution != 1024:
        run_config = _patch_config(config, work_dir.resolve(), texture_resolution)

    texmap_note = (
        f", {texture_resolution}px texture map" if export_texmap else ", vertex colors"
    )
    matting_note = ", v1.2 normal matting" if normal_matting else ""
    print(f"  Running InstantMesh ({quality}, {num_views} views{texmap_note}{matting_note})...")
    cmd = [
        sys.executable,
        str(run_py),
        str(run_config.resolve()),
        str(input_path.resolve()),
        "--output_path",
        str(output_dir.resolve()),
        "--no_rembg",  # generate.py already removed the background
        "--view",
        str(num_views),
        "--diffusion_steps",
        str(diffusion_steps),
    ]
    if export_texmap:
        cmd.append("--export_texmap")
    if normal_matting:
        cmd.append("--normal_matting")

    env = _with_project_pythonpath(os.environ.copy())
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if device.startswith("cuda"):
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    subprocess.run(cmd, check=True, cwd=instantmesh_dir, env=env)

    return load_mesh(_find_mesh_output(output_dir))


# ── Meshroom photogrammetry (external app, 3–4 real photos) ───────────────────

def _meshroom_root() -> Path:
    return Path(__file__).parent / "Meshroom"


def _meshroom_env() -> dict[str, str]:
    root = _meshroom_root()
    env = os.environ.copy()
    av_lib = root / "aliceVision" / "lib"
    av_bin = root / "aliceVision" / "bin"
    if av_lib.is_dir():
        env["LD_LIBRARY_PATH"] = f"{av_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    if av_bin.is_dir():
        env["PATH"] = f"{av_bin}:{env.get('PATH', '')}"
    return env


def _meshroom_batch_executable() -> Path:
    root = _meshroom_root()
    for candidate in (root / "meshroom_batch", root / "bin" / "meshroom_batch"):
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "Meshroom is not installed. Install the standalone app (not in venv):\n"
        "  ./install_meshroom.sh\n"
        "Or download Meshroom-*-linux.tar.gz from FossHub, place it in the project root,\n"
        "then re-run ./install_meshroom.sh"
    )


def _find_meshroom_mesh(output_dir: Path) -> Path:
    """Locate the textured OBJ from Meshroom's Publish step."""
    for name in ("texturedMesh.obj", "mesh.obj"):
        matches = sorted(output_dir.rglob(name))
        if not matches:
            continue
        for path in matches:
            if path.name == "texturedMesh.obj":
                return path
        return matches[0]
    raise RuntimeError(
        f"Meshroom produced no mesh in {output_dir}. "
        "Check photos overlap and plain background (see upgrade.txt)."
    )


# Object/turntable pipeline is for 3–6 photos around one item (not room-scale photogrammetry).
MESHROOM_DEFAULT_PIPELINE = "photogrammetryObject"
MESHROOM_SPARSE_OVERRIDES = [
    "StructureFromMotion:minAngleInitialPair=2.0",
    "StructureFromMotion:maxAngleInitialPair=70.0",
    "FeatureMatching:crossMatching=True",
    "FeatureMatching:guidedMatching=True",
    "ImageMatching:minNbImages=3",
    "ImageMatching:method=Sequential",
]
MESHROOM_MESHING_OVERRIDES = [
    "Meshing:estimateSpaceFromSfM=False",
    "Meshing:useBoundingBox=True",
    "Meshing:boundingBox.bboxScale.x=4.0",
    "Meshing:boundingBox.bboxScale.y=4.0",
    "Meshing:boundingBox.bboxScale.z=4.0",
    "Meshing:estimateSpaceMinObservations=2",
]


def _image_has_alpha(path: str | Path) -> bool:
    with Image.open(path) as img:
        if img.mode in ("RGBA", "LA"):
            return True
        if img.mode == "P" and "transparency" in img.info:
            return True
    return False


def _prepare_meshroom_image(src: Path, dest: Path) -> None:
    """Save a copy Meshroom can match — RGB on white, upscaled if too small."""
    img = Image.open(src)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        img = img.convert("RGB")

    # Phone/cutout exports are often ~500px — too small for reliable SIFT matching.
    min_side = 1200
    w, h = img.size
    if max(w, h) < min_side:
        scale = min_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    dest = dest.with_suffix(".jpg")
    img.save(dest, quality=95)


def run_meshroom(
    images: list[str],
    work_name: str = "input",
    meshroom_scale: int = -1,
    meshroom_pipeline: str = MESHROOM_DEFAULT_PIPELINE,
) -> object:
    """Process 3–4 photos into a textured mesh using Meshroom photogrammetry."""
    import shutil
    import subprocess

    batch = _meshroom_batch_executable()
    work_dir = Path("tmp_meshroom") / work_name
    input_dir = work_dir / "images"
    output_dir = work_dir / "output"
    cache_dir = work_dir / "cache"

    if work_dir.exists():
        shutil.rmtree(work_dir)
    input_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)

    for idx, src in enumerate(images, start=1):
        src_path = Path(src)
        dest = input_dir / f"{idx:02d}_{src_path.stem}"
        _prepare_meshroom_image(src_path, dest)
        print(f"  Prepared for Meshroom: {dest.with_suffix('.jpg').name}")

    print(f"  Expect ~8–15 min on RTX 3060 — Meshroom logs progress below.")
    attempts: list[tuple[str, list[str], list[str] | None]] = [
        (meshroom_pipeline, MESHROOM_SPARSE_OVERRIDES + MESHROOM_MESHING_OVERRIDES, None),
        ("photogrammetryDraft", MESHROOM_SPARSE_OVERRIDES, None),
    ]
    # If 3+ views but SfM only registers ~2, drop the middle (often a near-duplicate angle).
    if len(images) >= 3:
        subset = [images[0], images[-1]]
        attempts.insert(1, (meshroom_pipeline, MESHROOM_SPARSE_OVERRIDES + MESHROOM_MESHING_OVERRIDES, subset))

    last_error: subprocess.CalledProcessError | None = None
    for attempt_idx, (pipeline, overrides, image_subset) in enumerate(attempts, start=1):
        run_images = image_subset or images
        if image_subset:
            if work_dir.exists():
                shutil.rmtree(work_dir)
            input_dir.mkdir(parents=True)
            output_dir.mkdir(parents=True)
            cache_dir.mkdir(parents=True)
            for idx, src in enumerate(run_images, start=1):
                src_path = Path(src)
                dest = input_dir / f"{idx:02d}_{src_path.stem}"
                _prepare_meshroom_image(src_path, dest)
            print(f"  Retry subset: {len(run_images)} photos (dropped near-duplicate middle views)")

        stale_cache = Path("/tmp/MeshroomCache")
        if stale_cache.exists():
            shutil.rmtree(stale_cache)

        print(f"  Meshroom attempt {attempt_idx}/{len(attempts)}: {pipeline} ({len(run_images)} photos)")
        cmd = [
            str(batch),
            "--input",
            str(input_dir.resolve()),
            "--output",
            str(output_dir.resolve()),
            "--cache",
            str(cache_dir.resolve()),
            "--pipeline",
            pipeline,
            "--paramOverrides",
            *overrides,
        ]
        if meshroom_scale >= 0:
            cmd.extend(["--scale", str(meshroom_scale)])

        try:
            subprocess.run(cmd, check=True, env=_meshroom_env(), cwd=_meshroom_root())
            break
        except subprocess.CalledProcessError as exc:
            last_error = exc
            print(f"  Attempt {attempt_idx} failed (exit {exc.returncode}), trying next...")
    else:
        assert last_error is not None
        raise last_error

    mesh_path = _find_meshroom_mesh(output_dir)
    print(f"  Meshroom output: {mesh_path}")
    return load_mesh(mesh_path)


# ── InstantMesh output import ─────────────────────────────────────────────────

def load_mesh(mesh_path: str | Path):
    import trimesh

    mesh_path = Path(mesh_path)
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Mesh not found: {mesh_path}")

    # process=False keeps UVs/materials intact for textured OBJ exports.
    loaded = trimesh.load(mesh_path, force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise RuntimeError(f"No mesh geometry found in {mesh_path}")
        return loaded

    raise TypeError(f"Unsupported mesh type from {mesh_path}: {type(loaded).__name__}")


PRODUCTION_PRESET = {
    # Best look on RTX 3060 12 GB — matches the v2 run the user preferred.
    "quality": "medium",
    "views": 4,
    "texture_resolution": 1536,
    "diffusion_steps": 75,
    "input_size": 768,
}


def align_footprint_to_depth(mesh):
    """Rotate around Y so the longest footprint axis points front-to-back (Z)."""
    import trimesh

    def footprint_angle(vertices):
        xz = vertices[:, [0, 2]]
        centered = xz - xz.mean(axis=0)
        if centered.shape[0] < 3:
            return None
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        primary = eigvecs[:, int(np.argmax(eigvals))]
        angle = float(np.arctan2(primary[0], primary[1]))
        return float(np.degrees(angle))

    if isinstance(mesh, trimesh.Scene):
        chunks = [
            g.vertices
            for g in mesh.geometry.values()
            if isinstance(g, trimesh.Trimesh) and len(g.vertices) >= 3
        ]
        if not chunks:
            return mesh
        angle_deg = footprint_angle(np.vstack(chunks))
        if angle_deg is None or abs(angle_deg) < 12 or abs(angle_deg) > 78:
            return mesh
        center = mesh.centroid
        matrix = trimesh.transformations.rotation_matrix(
            -np.radians(angle_deg), [0, 1, 0], point=center
        )
        mesh.apply_transform(matrix)
        print(f"  Aligned footprint to room axes ({angle_deg:.0f}° Y rotation)")
        return mesh

    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 3:
        return mesh
    angle_deg = footprint_angle(mesh.vertices)
    if angle_deg is None or abs(angle_deg) < 12 or abs(angle_deg) > 78:
        return mesh
    center = mesh.centroid
    matrix = trimesh.transformations.rotation_matrix(
        -np.radians(angle_deg), [0, 1, 0], point=center
    )
    mesh.apply_transform(matrix)
    print(f"  Aligned footprint to room axes ({angle_deg:.0f}° Y rotation)")
    return mesh


def _as_trimesh(mesh):
    import trimesh

    if isinstance(mesh, trimesh.Scene):
        if not mesh.geometry:
            return mesh
        return mesh.to_geometry()
    return mesh


INSTANTMESH_CORRECTION_RX = 180.0
INSTANTMESH_CORRECTION_RY = 90.0
TRIPOSR_CORRECTION_RX = 0.0
MESHROOM_CORRECTION_RX = 0.0


def apply_rotation(mesh, rx=0.0, ry=0.0, rz=0.0):
    """Apply XYZ Euler rotations in degrees around the current bounds center."""
    import trimesh

    if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
        return mesh
    if isinstance(mesh, trimesh.Scene) and not mesh.geometry:
        return mesh
    if isinstance(mesh, trimesh.Trimesh) and len(mesh.vertices) < 3:
        return mesh

    for angle, axis in ((rx, [1, 0, 0]), (ry, [0, 1, 0]), (rz, [0, 0, 1])):
        if abs(float(angle or 0.0)) < 0.5:
            continue
        center = (mesh.bounds[0] + mesh.bounds[1]) / 2
        matrix = trimesh.transformations.rotation_matrix(
            np.radians(float(angle)),
            axis,
            point=center,
        )
        mesh.apply_transform(matrix)

    return mesh


def convert_z_up_to_y_up(mesh):
    """InstantMesh/TripoSR export Z-up; Roomia/Three.js expect Y-up."""
    import trimesh

    if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
        return mesh
    if isinstance(mesh, trimesh.Scene) and not mesh.geometry:
        return mesh
    if isinstance(mesh, trimesh.Trimesh) and len(mesh.vertices) < 3:
        return mesh

    ext = mesh.bounds[1] - mesh.bounds[0]
    is_z_up = ext[2] > max(ext[0], ext[1]) * 1.1

    if is_z_up:
        rotation = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
        mesh.apply_transform(rotation)
        print("  Converted Z-up → Y-up (Z-axis now up)")

    return mesh


def flip_if_upside_down(mesh):
    """Flip 180° around X when downward-facing surfaces sit above upward-facing ones."""
    import trimesh

    mesh = _as_trimesh(mesh)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 3:
        return mesh

    normals = mesh.face_normals
    down = normals[:, 1] < -0.5
    up = normals[:, 1] > 0.5
    if down.any() and up.any():
        down_y = mesh.triangles[down].mean(axis=(0, 1))[1]
        up_y = mesh.triangles[up].mean(axis=(0, 1))[1]
        if down_y > up_y:
            rot = trimesh.transformations.rotation_matrix(
                np.pi, [1, 0, 0], point=mesh.centroid
            )
            mesh.apply_transform(rot)
            print("  Corrected upside-down orientation")

    return mesh


def floor_and_center(mesh):
    """Center footprint on X/Z and put the bottom on Y=0."""
    import trimesh

    if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
        return mesh
    if isinstance(mesh, trimesh.Scene) and not mesh.geometry:
        return mesh
    if isinstance(mesh, trimesh.Trimesh) and len(mesh.vertices) < 3:
        return mesh

    bounds = mesh.bounds
    floor_offset = -bounds[0][1]
    cx = -(bounds[0][0] + bounds[1][0]) / 2
    cz = -(bounds[0][2] + bounds[1][2]) / 2
    mesh.apply_translation([cx, floor_offset, cz])
    return mesh


def orient_for_room_view(
    mesh,
    model_type: str = "instantmesh",
    rx: float | None = None,
    ry: float | None = None,
    rz: float | None = None,
):
    """Apply known generator corrections, then floor-snap and center."""
    import trimesh

    if isinstance(mesh, trimesh.Scene):
        if not mesh.geometry:
            return mesh
    elif not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 3:
        return mesh

    if any(value is not None for value in (rx, ry, rz)):
        mesh = apply_rotation(mesh, rx=rx or 0.0, ry=ry or 0.0, rz=rz or 0.0)
        print(f"  Manual orientation override: rx={rx or 0.0} ry={ry or 0.0} rz={rz or 0.0}")
    elif model_type == "instantmesh":
        mesh = apply_rotation(
            mesh,
            rx=INSTANTMESH_CORRECTION_RX,
            ry=INSTANTMESH_CORRECTION_RY,
        )
        print(
            f"  Applied InstantMesh correction: "
            f"rx={INSTANTMESH_CORRECTION_RX:g}° ry={INSTANTMESH_CORRECTION_RY:g}°"
        )
    elif model_type == "triposr":
        mesh = apply_rotation(mesh, rx=TRIPOSR_CORRECTION_RX)
        print(f"  Applied TripoSR correction: rx={TRIPOSR_CORRECTION_RX:g}°")
    elif model_type == "meshroom":
        mesh = apply_rotation(mesh, rx=MESHROOM_CORRECTION_RX)
        print(f"  Applied Meshroom correction: rx={MESHROOM_CORRECTION_RX:g}°")
    else:
        print(f"  Unknown model type '{model_type}': skipping orientation correction")

    mesh = floor_and_center(mesh)
    print("  Floor-snapped and centered")
    return mesh


def scale_and_position(
    mesh,
    width_m: float,
    depth_m: float,
    height_m: float,
    keep_proportions: bool = False,
    scale_mode: str = "height",
):
    import trimesh

    # TripoSR returns Trimesh; textured InstantMesh OBJ may load as Scene.
    if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
        mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)

    bounds = mesh.bounds
    current = bounds[1] - bounds[0]  # [x_size, y_size, z_size]

    if any(d < 1e-6 for d in current):
        print("  Warning: degenerate mesh dimension detected")
        return mesh

    # Assign the larger horizontal target to the larger mesh axis.
    if current[0] >= current[2]:
        target_x, target_z = max(width_m, depth_m), min(width_m, depth_m)
    else:
        target_x, target_z = min(width_m, depth_m), max(width_m, depth_m)

    if keep_proportions:
        if scale_mode == "height":
            s = height_m / current[1]
            label = f"height → {height_m}m"
        elif scale_mode == "longest":
            targets = [target_x, height_m, target_z]
            s = max(t / c for t, c in zip(targets, current) if c > 1e-6)
            label = "longest axis"
        else:  # fit
            s = min(target_x / current[0], height_m / current[1], target_z / current[2])
            label = "fit inside box"
        scale = np.array([s, s, s])
        print(f"  Uniform scale ×{s:.3f} ({label}, proportions preserved)")
    else:
        scale = np.array([
            target_x / current[0],
            height_m / current[1],
            target_z / current[2],
        ])
        # Warn if the fit demands a strong non-uniform stretch.
        ratio = float(scale.max() / scale.min())
        if ratio > 1.5:
            print(
                f"  Note: non-uniform fit (axis stretch ×{ratio:.2f}). "
                "If it looks distorted, re-run with --keep-proportions."
            )

    matrix = np.eye(4)
    matrix[0, 0] = scale[0]
    matrix[1, 1] = scale[1]
    matrix[2, 2] = scale[2]
    mesh.apply_transform(matrix)
    if isinstance(mesh, trimesh.Trimesh):
        mesh.fix_normals()

    # Place on floor (y=0), centre on X and Z
    floor_offset = -mesh.bounds[0][1]
    cx = -(mesh.bounds[0][0] + mesh.bounds[1][0]) / 2
    cz = -(mesh.bounds[0][2] + mesh.bounds[1][2]) / 2
    mesh.apply_translation([cx, floor_offset, cz])

    return mesh


# ── Mesh cleanup / finalization ───────────────────────────────────────────────

def finalize_mesh(mesh):
    """Drop tiny specks only — never discard major parts (that flatten the model)."""
    import trimesh

    def clean_one(geom):
        if not isinstance(geom, trimesh.Trimesh):
            return geom
        try:
            geom.merge_vertices()
            geom.update_faces(geom.nondegenerate_faces())
            geom.update_faces(geom.unique_faces())
            geom.remove_infinite_values()

            components = geom.split(only_watertight=False)
            if len(components) > 1:
                biggest = max(c.area for c in components)
                # Remove dust-sized specks only (< 0.5% of main part).
                kept = [c for c in components if c.area >= 0.005 * biggest]
                removed = len(components) - len(kept)
                if removed:
                    print(f"  Removed {removed} speck(s), kept {len(kept)} part(s)")
                if len(kept) == 1:
                    geom = kept[0]
                else:
                    # Keep parts separate in a Scene — concatenating caused holes.
                    scene = trimesh.Scene()
                    for i, part in enumerate(kept):
                        part.fix_normals()
                        scene.add_geometry(part, geom_name=f"part_{i}")
                    return scene

            geom.fix_normals()
        except Exception as exc:
            print(f"  Cleanup skipped ({exc})")
        return geom

    if isinstance(mesh, trimesh.Scene):
        out = trimesh.Scene()
        for name, geom in mesh.geometry.items():
            cleaned = clean_one(geom)
            if isinstance(cleaned, trimesh.Scene):
                for sub_name, sub in cleaned.geometry.items():
                    out.add_geometry(sub, geom_name=f"{name}_{sub_name}")
            else:
                out.add_geometry(cleaned, geom_name=name)
        return out
    cleaned = clean_one(mesh)
    return cleaned


def enhance_textures(mesh):
    """Light post on baked texture maps — contrast + sharpen without re-baking."""
    import trimesh

    def _enhance_image(img: Image.Image) -> Image.Image:
        rgb = img.convert("RGB")
        rgb = ImageEnhance.Contrast(rgb).enhance(1.10)
        rgb = ImageEnhance.Color(rgb).enhance(1.05)
        return rgb.filter(ImageFilter.UnsharpMask(radius=1.5, percent=90, threshold=2))

    def proc(geom):
        if not isinstance(geom, trimesh.Trimesh):
            return geom
        vis = geom.visual
        mat = getattr(vis, "material", None)
        if mat is None:
            return geom

        tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        if tex is None:
            return geom
        if not isinstance(tex, Image.Image):
            tex = Image.fromarray(tex)

        enhanced = _enhance_image(tex)
        if hasattr(mat, "baseColorTexture"):
            mat.baseColorTexture = enhanced
        if hasattr(mat, "image"):
            mat.image = enhanced
        if hasattr(mat, "metallicFactor"):
            mat.metallicFactor = 0.0
        if hasattr(mat, "roughnessFactor"):
            mat.roughnessFactor = 0.75
        return geom

    if isinstance(mesh, trimesh.Scene):
        for name, geom in mesh.geometry.items():
            mesh.geometry[name] = proc(geom)
        return mesh
    return proc(mesh)


_REALESRGAN_MODEL = None


def _get_realesrgan_model(device: str = "cuda"):
    """Load Real-ESRGAN x2 (via spandrel — no basicsr needed)."""
    global _REALESRGAN_MODEL
    if _REALESRGAN_MODEL is not None:
        return _REALESRGAN_MODEL

    import torch
    from spandrel import ModelLoader

    weights = Path(__file__).parent / "models" / "RealESRGAN_x2plus.pth"
    if not weights.is_file():
        raise FileNotFoundError(
            f"Real-ESRGAN weights not found at {weights}\n"
            "Download:\n"
            "  curl -L -o models/RealESRGAN_x2plus.pth "
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
        )

    dev = torch.device(device if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model = ModelLoader().load_from_file(str(weights)).to(dev).eval()
    _REALESRGAN_MODEL = (model, dev)
    print(f"  Real-ESRGAN x{model.scale} loaded on {dev}")
    return _REALESRGAN_MODEL


def _upscale_image_tiled(model, device, img: Image.Image, tile: int = 384) -> Image.Image:
    """Run Real-ESRGAN on large textures in tiles (12 GB safe)."""
    import torch

    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    scale = model.scale
    out = np.zeros((h * scale, w * scale, 3), dtype=np.uint8)

    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y2, x2 = min(y + tile, h), min(x + tile, w)
            crop = arr[y:y2, x:x2]
            with torch.inference_mode():
                t = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float().div(255).to(device)
                if device.type == "cuda":
                    with torch.autocast("cuda"):
                        up = model(t)
                else:
                    up = model(t)
            up_np = (
                up.squeeze(0).permute(1, 2, 0).clamp(0, 1).float().cpu().numpy() * 255
            ).astype(np.uint8)
            out[y * scale : y2 * scale, x * scale : x2 * scale] = up_np

    return Image.fromarray(out)


def ai_enhance_textures(mesh, device: str = "cuda", tile: int = 384):
    """Upscale baked texture maps 2x with Real-ESRGAN."""
    import trimesh

    model, dev = _get_realesrgan_model(device)
    cache: dict[str, Image.Image] = {}

    def _tex_key(tex: Image.Image) -> str:
        rgb = tex.convert("RGB")
        return f"{rgb.size}-{hash(rgb.tobytes())}"

    def _get_texture(geom):
        if not isinstance(geom, trimesh.Trimesh):
            return None, None
        mat = getattr(geom.visual, "material", None)
        if mat is None:
            return None, None
        tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        return mat, tex

    def _apply(mat, enhanced: Image.Image):
        if hasattr(mat, "baseColorTexture"):
            mat.baseColorTexture = enhanced
        if hasattr(mat, "image"):
            mat.image = enhanced
        if hasattr(mat, "metallicFactor"):
            mat.metallicFactor = 0.0
        if hasattr(mat, "roughnessFactor"):
            mat.roughnessFactor = 0.75

    def enhance_one(geom):
        mat, tex = _get_texture(geom)
        if mat is None or tex is None:
            return geom
        if not isinstance(tex, Image.Image):
            tex = Image.fromarray(tex)
        if tex.width * tex.height < 512 * 512:
            print(f"  Skipping AI enhance ({tex.width}x{tex.height} too small)")
            return geom

        key = _tex_key(tex)
        if key not in cache:
            print(f"  AI upscaling texture {tex.width}x{tex.height} → {tex.width * model.scale}x{tex.height * model.scale}...")
            cache[key] = _upscale_image_tiled(model, dev, tex, tile=tile)
        _apply(mat, cache[key])
        return geom

    if isinstance(mesh, trimesh.Scene):
        for name, geom in mesh.geometry.items():
            mesh.geometry[name] = enhance_one(geom)
        return mesh
    return enhance_one(mesh)


# ── GLB export ────────────────────────────────────────────────────────────────

def export_glb(mesh, output_path: str):
    import trimesh

    os.makedirs(Path(output_path).parent, exist_ok=True)
    if isinstance(mesh, trimesh.Scene):
        # Export the Scene directly so node transforms applied during orientation
        # are preserved. Unwrapping single-geometry scenes drops those transforms.
        mesh.export(output_path, file_type="glb")
        return
    scene = trimesh.Scene()
    scene.add_geometry(mesh)
    scene.export(output_path, file_type="glb")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Roomia 3D Furniture Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Image order matters:\n"
            "  1st  = front (or slight three-quarter) - used by triposr/instantmesh\n"
            "  2nd+ = side / angle shots (optional, kept for records)\n"
            "\n"
            "Dimensions are in metres (240cm -> 2.4)."
        ),
    )
    parser.add_argument(
        "--images",
        nargs="+",
        default=[],
        metavar="PATH",
        help="1–3 photos; FIRST is used for image-based reconstruction",
    )
    parser.add_argument(
        "--model",
        choices=["triposr", "instantmesh", "meshroom"],
        default="triposr",
        help="Local reconstruction mode (meshroom = 3–4 real photos via Meshroom)",
    )
    parser.add_argument("--width", type=float, required=True, help="Width in metres (left-right)")
    parser.add_argument("--depth", type=float, required=True, help="Depth in metres (front-back)")
    parser.add_argument("--height", type=float, required=True, help="Height in metres")
    parser.add_argument("--output", type=str, required=True, help="Output path (.glb)")
    parser.add_argument("--resolution", type=int, default=256, help="Mesh resolution (128/256/512)")
    parser.add_argument("--no-rembg", action="store_true", help="Skip background removal")
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Only save the model input preview, skip 3D generation",
    )
    parser.add_argument(
        "--quality",
        choices=["low", "medium", "base", "large"],
        default="medium",
        help="InstantMesh quality: medium (production default for 12 GB).",
    )
    parser.add_argument(
        "--production",
        action="store_true",
        help="Production quality preset (base grid, 6 views, 2048px texture) — 12 GB limit",
    )
    parser.add_argument(
        "--hq",
        action="store_true",
        help="Alias for --production",
    )
    parser.add_argument(
        "--export-texmap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export a UV texture map for InstantMesh (default: on; use --no-export-texmap if OOM)",
    )
    parser.add_argument(
        "--views",
        type=int,
        choices=[4, 6],
        default=4,
        help="InstantMesh input views (4 = 12 GB safe default)",
    )
    parser.add_argument(
        "--texture-resolution",
        type=int,
        default=1536,
        help="Baked texture map size (1536 = production default for 12 GB)",
    )
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        default=75,
        help="Zero123++ multiview denoising steps",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=768,
        help="Max side length for InstantMesh input image",
    )
    parser.add_argument(
        "--scale-mode",
        choices=["height", "longest", "fit"],
        default="height",
        help="Uniform scale strategy: height (default), longest, or fit inside box",
    )
    parser.add_argument(
        "--exact-dimensions",
        action="store_true",
        help="Force exact W×D×H even if it stretches textures (not recommended for textured models)",
    )
    parser.add_argument(
        "--keep-proportions",
        action="store_true",
        help="Scale uniformly (default for textured InstantMesh; use --scale-mode to pick strategy)",
    )
    parser.add_argument(
        "--ai-enhance",
        action="store_true",
        help="Upscale textures 2x with Real-ESRGAN after baking (needs models/RealESRGAN_x2plus.pth)",
    )
    parser.add_argument(
        "--normal-matting",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Zero123++ v1.2 normal ControlNet + matting for sharper multiview masks (InstantMesh)",
    )
    parser.add_argument(
        "--no-finalize",
        action="store_true",
        help="Skip mesh cleanup (floater removal + normal repair)",
    )
    parser.add_argument(
        "--instantmesh-on-meshroom-fail",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If Meshroom cannot align photos, fall back to InstantMesh on the first image",
    )
    parser.add_argument(
        "--meshroom-pipeline",
        type=str,
        default=MESHROOM_DEFAULT_PIPELINE,
        help="Meshroom template: photogrammetryObjectTurntable (default), photogrammetryObject, photogrammetry",
    )
    parser.add_argument(
        "--meshroom-scale",
        type=int,
        default=-1,
        help="Meshroom depth-map downscale (-1 = default, 2 = faster/less VRAM)",
    )
    parser.add_argument(
        "--fix-rx",
        type=float,
        default=None,
        help="Manual X rotation override in degrees (for example -90, 90, 180)",
    )
    parser.add_argument(
        "--fix-ry",
        type=float,
        default=None,
        help="Manual Y rotation override in degrees",
    )
    parser.add_argument(
        "--fix-rz",
        type=float,
        default=None,
        help="Manual Z rotation override in degrees",
    )
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    args = parser.parse_args()

    if args.model == "instantmesh" and (args.production or args.hq):
        args.quality = PRODUCTION_PRESET["quality"]
        args.views = PRODUCTION_PRESET["views"]
        args.texture_resolution = PRODUCTION_PRESET["texture_resolution"]
        args.diffusion_steps = PRODUCTION_PRESET["diffusion_steps"]
        args.input_size = PRODUCTION_PRESET["input_size"]
        vram = _vram_gb()
        if 0 < vram <= 13:
            print(f"  Production preset on {vram:.0f} GB GPU — close other GPU apps.\n")

    if len(args.images) < 1:
        print(f"Error: --model {args.model} needs at least 1 image")
        sys.exit(1)

    try:
        resolved_images = resolve_image_paths(args.images)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    if args.model == "meshroom":
        if len(resolved_images) < 3:
            print(
                f"Error: meshroom needs at least 3 photos (got {len(resolved_images)}). "
                "Add front, side, and top/back views to the folder."
            )
            sys.exit(1)
        if len(resolved_images) > 6:
            print(
                f"Warning: {len(resolved_images)} photos — Meshroom works best with 3–4 "
                "overlapping views."
            )
    elif len(resolved_images) > 3:
        print("Warning: more than 3 images given; only the first is used for the mesh")

    for path in resolved_images:
        if not Path(path).is_file():
            print(f"Error: image not found: {path}")
            sys.exit(1)

    if not args.output.endswith(".glb"):
        args.output += ".glb"

    primary = resolved_images[0]
    extras = resolved_images[1:]

    print(f"\n{'=' * 50}")
    print(f"  Furniture: {Path(args.output).stem}")
    print(f"  Mode: {args.model}")
    if args.model == "instantmesh":
        views = args.views
        print(f"  Quality: {args.quality}")
        print(f"  Texture: {args.texture_resolution}px, {views} views, {args.diffusion_steps} diffusion steps")
        if args.normal_matting:
            print("  Multiview: Zero123++ v1.2 normal matting")
        vram = _vram_gb()
        if vram:
            print(f"  GPU VRAM: {vram:.1f} GB")
    elif args.model == "meshroom":
        print(f"  Photogrammetry: Meshroom / {args.meshroom_pipeline} ({len(resolved_images)} photos)")
        print("  Tip: plain background, 45° front/side, object fills 70–80% of frame")
    print(f"  Dimensions: {args.width}m W x {args.depth}m D x {args.height}m H")
    print(f"  Images: {len(resolved_images)}")
    if args.model == "meshroom":
        for i, path in enumerate(resolved_images, start=1):
            print(f"  Photo {i}: {path}")
    else:
        print(f"  Primary (mesh): {primary}")
        for i, path in enumerate(extras, start=2):
            print(f"  Extra view {i}:   {path}")
        if extras and args.model != "meshroom":
            print(f"  Note: {args.model} uses the first image for reconstruction.")
            print("        Accurate --width/--depth/--height set the real size.")
    print(f"{'=' * 50}\n")

    if args.model == "meshroom":
        # Photogrammetry needs real photos — no rembg / no synthetic prep.
        preview_path = Path(args.output).with_suffix(".input.png")
        Image.open(primary).convert("RGB").save(preview_path)
        print(f"  Saved reference photo: {preview_path}")
    else:
        front = clean_and_prepare_image(
            primary,
            args.model,
            remove_bg=not args.no_rembg,
            input_size=args.input_size if args.model == "instantmesh" else 0,
        )
        preview_path = Path(args.output).with_suffix(".input.png")
        front.save(preview_path)
        print(f"  Saved model input preview: {preview_path}")

    if args.preview_only:
        print("\nPreview mode: open the .input.png file before generating the mesh.")
        if args.model == "meshroom":
            print("For meshroom, confirm all photos in the folder look good, then rerun.")
        else:
            print("If the object is cleanly isolated, rerun without --preview-only.")
        sys.exit(0)

    if args.model == "meshroom":
        try:
            raw_mesh = run_meshroom(
                resolved_images,
                work_name=Path(args.output).stem,
                meshroom_scale=args.meshroom_scale,
                meshroom_pipeline=args.meshroom_pipeline,
            )
        except subprocess.CalledProcessError:
            if not args.instantmesh_on_meshroom_fail:
                raise
            print("\n  Meshroom could not align these photos (need 4 originals with plain bg, 45° apart).")
            print("  Falling back to InstantMesh on the first image...")
            front = clean_and_prepare_image(
                primary,
                "instantmesh",
                remove_bg=not args.no_rembg,
                input_size=args.input_size,
            )
            # Cutout inputs break v1.2 matting (no background in multiviews).
            fallback_matting = args.normal_matting and not _image_has_alpha(primary)
            if args.normal_matting and not fallback_matting:
                print("  Skipping normal matting (input is already a cutout PNG).")
            raw_mesh = run_instantmesh(
                front,
                device=args.device,
                quality=args.quality,
                export_texmap=args.export_texmap,
                num_views=args.views,
                texture_resolution=args.texture_resolution,
                diffusion_steps=args.diffusion_steps,
                normal_matting=fallback_matting,
            )
            args.model = "instantmesh"  # texture finalize path below
    elif args.model == "instantmesh":
        # Cutout inputs break v1.2 matting (no background in multiviews).
        use_matting = args.normal_matting and not _image_has_alpha(primary)
        if args.normal_matting and not use_matting:
            print("  Skipping normal matting (input is already a cutout PNG).")
        raw_mesh = run_instantmesh(
            front,
            device=args.device,
            quality=args.quality,
            export_texmap=args.export_texmap,
            num_views=args.views,
            texture_resolution=args.texture_resolution,
            diffusion_steps=args.diffusion_steps,
            normal_matting=use_matting,
        )
    else:
        raw_mesh = run_triposr(front, resolution=args.resolution, device=args.device)

    if not args.no_finalize:
        print("  Finalizing mesh (cleanup)...")
        raw_mesh = finalize_mesh(raw_mesh)

    if args.model == "instantmesh" and args.export_texmap:
        if args.ai_enhance:
            print("  AI upscaling textures (Real-ESRGAN 2x)...")
            try:
                raw_mesh = ai_enhance_textures(raw_mesh, device=args.device)
            except FileNotFoundError as exc:
                print(f"  Warning: {exc}")
                print("  Falling back to basic texture enhance.")
                raw_mesh = enhance_textures(raw_mesh)
        else:
            print("  Enhancing baked textures...")
            raw_mesh = enhance_textures(raw_mesh)
    elif args.model == "meshroom":
        print("  Enhancing photogrammetry textures...")
        raw_mesh = enhance_textures(raw_mesh)

    raw_mesh = orient_for_room_view(
        raw_mesh,
        model_type=args.model,
        rx=args.fix_rx,
        ry=args.fix_ry,
        rz=args.fix_rz,
    )

    keep_props = args.keep_proportions or (
        args.model in ("instantmesh", "meshroom")
        and (args.model != "instantmesh" or args.export_texmap)
        and not args.exact_dimensions
    )
    if keep_props and not args.keep_proportions:
        print("  Using uniform scale (preserves texture — use --exact-dimensions to force W×D×H)")

    print(f"  Scaling to {args.width}m × {args.depth}m × {args.height}m...")
    scaled = scale_and_position(
        raw_mesh,
        args.width,
        args.depth,
        args.height,
        keep_proportions=keep_props,
        scale_mode=args.scale_mode,
    )

    bounds = scaled.bounds
    actual = bounds[1] - bounds[0]
    print(
        f"  Actual size after scale: {actual[0]:.2f}m W × {actual[2]:.2f}m D × {actual[1]:.2f}m H"
    )

    export_glb(scaled, args.output)

    size_kb = os.path.getsize(args.output) / 1024
    print(f"\n✓ Done: {args.output} ({size_kb:.0f} KB)")
    print("  Upload to Supabase Storage → public/models/")
    print(f"  Then run: python upload.py --file {args.output}\n")


if __name__ == "__main__":
    main()
