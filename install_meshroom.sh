#!/usr/bin/env bash
# Install Meshroom as a standalone app (NOT in the Python venv).
# Run from furniture-3d-gen/:  ./install_meshroom.sh
#
# Meshroom uses your NVIDIA GPU via AliceVision.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

INSTALL_DIR="$ROOT/Meshroom"

if [[ -x "$INSTALL_DIR/meshroom_batch" ]]; then
  echo "Meshroom already installed at $INSTALL_DIR"
  exit 0
fi

# FossHub hosts Linux builds (GitHub release page links there, no direct GH asset).
ARCHIVE=""
for candidate in \
  Meshroom-*-Linux.tar.gz \
  Meshroom-*-linux.tar.gz \
  Meshroom-2023.1.0-linux.tar.gz \
  Meshroom-2023.3.0-linux.tar.gz; do
  # shellcheck disable=SC2086
  for f in $candidate; do
    if [[ -f "$f" ]]; then
      ARCHIVE="$f"
      break 2
    fi
  done
done

if [[ -z "$ARCHIVE" ]]; then
  echo "Meshroom tarball not found in project root."
  echo
  echo "Download manually from FossHub:"
  echo "  https://www.fosshub.com/Meshroom.html"
  echo "  (pick Meshroom-2023.x.x-linux.tar.gz)"
  echo
  echo "Save it here, then re-run:  ./install_meshroom.sh"
  exit 1
fi

echo "==> Extracting $ARCHIVE to $INSTALL_DIR ..."
rm -rf "$INSTALL_DIR"
mkdir -p "$INSTALL_DIR"
tar -xzf "$ARCHIVE" -C "$INSTALL_DIR" --strip-components=1

if [[ ! -f "$INSTALL_DIR/meshroom_batch" ]]; then
  echo "Error: meshroom_batch not found after extract."
  exit 1
fi

chmod +x "$INSTALL_DIR/meshroom_batch" "$INSTALL_DIR/meshroom_compute" 2>/dev/null || true

echo "==> Smoke test..."
export LD_LIBRARY_PATH="$INSTALL_DIR/aliceVision/lib:${LD_LIBRARY_PATH:-}"
export PATH="$INSTALL_DIR/aliceVision/bin:$PATH"
"$INSTALL_DIR/meshroom_batch" --help | head -5

echo
echo "Done. Meshroom installed at: $INSTALL_DIR"
echo
echo "Add 3–4 photos per item:"
echo "  photos/bed/    →  python generate.py --model meshroom --images photos/bed/ ..."
echo "  photos/chair/  →  python generate.py --model meshroom --images photos/chair/ ..."
