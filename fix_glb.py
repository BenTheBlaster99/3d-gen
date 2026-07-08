#!/usr/bin/env python3
"""Normalize existing GLB files for Roomia (Y-up, floor-aligned, single baked mesh)."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate import export_glb, orient_for_room_view


def fix_glb(input_path: str, output_path: str | None = None) -> Path:
    import trimesh

    src = Path(input_path)
    dst = Path(output_path) if output_path else src
    print(f"Fixing {src} → {dst}")

    mesh = trimesh.load(src, force="scene", process=False)
    mesh = orient_for_room_view(mesh)
    export_glb(mesh, str(dst))

    baked = trimesh.load(dst, force="scene").to_geometry()
    ext = baked.bounds[1] - baked.bounds[0]
    print(
        f"  Done: {ext[0]:.2f}m W × {ext[2]:.2f}m D × {ext[1]:.2f}m H "
        f"({len(baked.vertices)} verts)"
    )
    return dst


def main():
    parser = argparse.ArgumentParser(description="Normalize GLB models for Roomia studio")
    parser.add_argument("inputs", nargs="+", help="Input .glb file(s)")
    parser.add_argument(
        "-o",
        "--output",
        help="Output path (only valid with a single input; default: overwrite input)",
    )
    args = parser.parse_args()

    if args.output and len(args.inputs) != 1:
        parser.error("--output requires exactly one input file")

    for path in args.inputs:
        fix_glb(path, args.output)


if __name__ == "__main__":
    main()
