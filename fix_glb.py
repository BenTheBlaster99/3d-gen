#!/usr/bin/env python3
"""
Re-normalize existing GLB files for Roomia.

Applies the same generator-specific orientation corrections as generate.py,
then re-exports without regenerating the model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from generate import export_glb, orient_for_room_view


def fix_glb(
    input_path: str,
    output_path: str | None = None,
    model_type: str = "instantmesh",
    rx: float | None = None,
    ry: float | None = None,
    rz: float | None = None,
) -> Path:
    import trimesh

    src = Path(input_path)
    dst = Path(output_path) if output_path else src
    print(f"\nFixing: {src}")

    mesh = trimesh.load(src, force="scene", process=False)
    before = mesh.bounds[1] - mesh.bounds[0]
    print(f"  Before: {before[0]:.2f}m W x {before[2]:.2f}m D x {before[1]:.2f}m H")

    mesh = orient_for_room_view(mesh, model_type=model_type, rx=rx, ry=ry, rz=rz)
    export_glb(mesh, str(dst))

    check = trimesh.load(dst, force="scene", process=False)
    if check.bounds is not None:
        ext = check.bounds[1] - check.bounds[0]
        min_y = float(check.bounds[0][1])
        print(f"  After:  {ext[0]:.2f}m W x {ext[2]:.2f}m D x {ext[1]:.2f}m H")
        print(f"  Floor Y: {min_y:.4f} (should be ~0.0)")
        if abs(min_y) > 0.01:
            print("  Warning: floor is not at Y=0; inspect this model.")
        else:
            print("  Floor correctly at Y=0")
    else:
        print("  Warning: could not verify exported bounds.")

    return dst


def main():
    parser = argparse.ArgumentParser(description="Re-normalize GLB models for Roomia")
    parser.add_argument("inputs", nargs="+", help="Input .glb file(s)")
    parser.add_argument(
        "-o",
        "--output",
        help="Output path (only valid with a single input; default: overwrite input)",
    )
    parser.add_argument(
        "--model-type",
        default="instantmesh",
        choices=["instantmesh", "triposr", "meshroom", "cc0"],
        help="Which generator produced this model",
    )
    parser.add_argument("--rx", type=float, default=None, help="Manual X rotation override")
    parser.add_argument("--ry", type=float, default=None, help="Manual Y rotation override")
    parser.add_argument("--rz", type=float, default=None, help="Manual Z rotation override")
    args = parser.parse_args()

    if args.output and len(args.inputs) != 1:
        parser.error("--output requires exactly one input file")

    for path in args.inputs:
        fix_glb(path, args.output, args.model_type, args.rx, args.ry, args.rz)

    print("\nDone. Run upload.py to push fixed files to Supabase.")


if __name__ == "__main__":
    main()
