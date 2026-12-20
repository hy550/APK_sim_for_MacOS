#!/bin/zsh
# Build and ad-hoc sign the apksim macOS Apple Silicon optimization shims:
#   - libapksim_sdl2_60hz.dylib  (Zero-GPU IOSurface CALayer presenter, fastcap.sock,
#                                 60/15/5 FPS throttle, 1% low pacer, fork-child guard)
#   - gpu_shim/libEGL.dylib      (V3 1-CB/frame Unity direct-IOSurface + Performance-core QoS)
#   - gpu_shim/libGLESv2.dylib   (Zero-GPU Flinger fast path, TBDR invalidate, RT pacing)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FORCE=0
if [ "${1:-}" = "--force" ] || [ "${1:-}" = "-f" ]; then
  FORCE=1
fi

if ! command -v clang >/dev/null 2>&1; then
  echo "[build] clang not found. Install Xcode Command Line Tools: xcode-select --install" >&2
  exit 1
fi

# Locate Google Android CLI apksim host lib64 directory automatically
resolve_host_libdir() {
  if [ -n "${APKSIM_HOST_LIBDIR:-}" ] && [ -d "$APKSIM_HOST_LIBDIR" ]; then
    echo "$APKSIM_HOST_LIBDIR"
    return 0
  fi
  local candidates=("$HOME/.android/cli/packs"/*/apksim/lib/apksim/host/lib64(N))
  if (( ${#candidates[@]} == 0 )); then
    return 1
  fi
  # Pick the latest version directory (sorted lexicographically)
  printf '%s\n' "${candidates[@]}" | sort -V | tail -n 1
}

if ! HOST_LIBDIR="$(resolve_host_libdir)"; then
  echo "[build] Google Android CLI apksim pack not found under ~/.android/cli/packs/*/apksim" >&2
  echo "[build] Install Android CLI & apksim first, or set APKSIM_HOST_LIBDIR=/path/to/host/lib64" >&2
  exit 1
fi

REAL_SDL2="$HOST_LIBDIR/libSDL2-2.0.0.dylib"
REAL_ANGLE_DIR="$HOST_LIBDIR/angle"
REAL_EGL="$REAL_ANGLE_DIR/libEGL.dylib"
REAL_GLESV2="$REAL_ANGLE_DIR/libGLESv2.dylib"

for f in "$REAL_SDL2" "$REAL_EGL" "$REAL_GLESV2"; do
  if [ ! -f "$f" ]; then
    echo "[build] Missing required apksim library: $f" >&2
    exit 1
  fi
done

mkdir -p "$SCRIPT_DIR/gpu_shim"

needs_build() {
  local src="$1"
  local dst="$2"
  [ "$FORCE" = "1" ] || [ ! -f "$dst" ] || [ "$src" -nt "$dst" ]
}

BUILT=0

if needs_build "$SCRIPT_DIR/apksim_sdl2_shim.m" "$SCRIPT_DIR/libapksim_sdl2_60hz.dylib"; then
  echo "[build] Compiling libapksim_sdl2_60hz.dylib (re-exporting $REAL_SDL2)..."
  clang -O3 -dynamiclib -fobjc-arc -Wall -Wextra \
    -DREAL_LIB_PATH="\"$REAL_SDL2\"" \
    -Wl,-reexport_library,"$REAL_SDL2" \
    -Wl,-rpath,"$HOST_LIBDIR" \
    -install_name "$SCRIPT_DIR/libapksim_sdl2_60hz.dylib" \
    -framework Cocoa -framework QuartzCore -framework IOSurface \
    -framework Metal -framework CoreGraphics -lz \
    "$SCRIPT_DIR/apksim_sdl2_shim.m" \
    -o "$SCRIPT_DIR/libapksim_sdl2_60hz.dylib.tmp"
  codesign --force --sign - "$SCRIPT_DIR/libapksim_sdl2_60hz.dylib.tmp" >/dev/null 2>&1
  mv "$SCRIPT_DIR/libapksim_sdl2_60hz.dylib.tmp" "$SCRIPT_DIR/libapksim_sdl2_60hz.dylib"
  BUILT=1
fi

if needs_build "$SCRIPT_DIR/apksim_gpu_opt.c" "$SCRIPT_DIR/gpu_shim/libEGL.dylib"; then
  echo "[build] Compiling gpu_shim/libEGL.dylib (re-exporting $REAL_EGL)..."
  clang -O3 -dynamiclib -Wall -Wextra \
    -DMODE_EGL \
    -DREAL_LIB_PATH="\"$REAL_EGL\"" \
    -DSHIM_GLES_PATH="\"$SCRIPT_DIR/gpu_shim/libGLESv2.dylib\"" \
    -Wl,-reexport_library,"$REAL_EGL" \
    -Wl,-rpath,"$REAL_ANGLE_DIR" \
    -install_name "$SCRIPT_DIR/gpu_shim/libEGL.dylib" \
    "$SCRIPT_DIR/apksim_gpu_opt.c" \
    -o "$SCRIPT_DIR/gpu_shim/libEGL.dylib.tmp"
  codesign --force --sign - "$SCRIPT_DIR/gpu_shim/libEGL.dylib.tmp" >/dev/null 2>&1
  mv "$SCRIPT_DIR/gpu_shim/libEGL.dylib.tmp" "$SCRIPT_DIR/gpu_shim/libEGL.dylib"
  BUILT=1
fi

if needs_build "$SCRIPT_DIR/apksim_gpu_opt.c" "$SCRIPT_DIR/gpu_shim/libGLESv2.dylib"; then
  echo "[build] Compiling gpu_shim/libGLESv2.dylib (re-exporting $REAL_GLESV2)..."
  clang -O3 -dynamiclib -Wall -Wextra \
    -DMODE_GLESV2 \
    -DREAL_LIB_PATH="\"$REAL_GLESV2\"" \
    -DREAL_EGL_PATH="\"$REAL_EGL\"" \
    -Wl,-reexport_library,"$REAL_GLESV2" \
    -Wl,-rpath,"$REAL_ANGLE_DIR" \
    -install_name "$SCRIPT_DIR/gpu_shim/libGLESv2.dylib" \
    -framework IOSurface -framework CoreFoundation \
    "$SCRIPT_DIR/apksim_gpu_opt.c" \
    -o "$SCRIPT_DIR/gpu_shim/libGLESv2.dylib.tmp"
  codesign --force --sign - "$SCRIPT_DIR/gpu_shim/libGLESv2.dylib.tmp" >/dev/null 2>&1
  mv "$SCRIPT_DIR/gpu_shim/libGLESv2.dylib.tmp" "$SCRIPT_DIR/gpu_shim/libGLESv2.dylib"
  BUILT=1
fi

if [ "$BUILT" = "1" ]; then
  echo "[build] All shims built and ad-hoc signed successfully."
else
  echo "[build] Shims are up to date (use --force to rebuild)."
fi
