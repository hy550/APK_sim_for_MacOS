#!/bin/zsh
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/Library/Android/sdk/platform-tools:/opt/homebrew/bin:/usr/local/bin:$PATH"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PKG="${APKSIM_PKG:-com.tencent.tmgp.bilibili.blhx}"
PROFILE="${APKSIM_PROFILE:-$SCRIPT_DIR/azurlane_720p_80dpi.json}"

# Optional --apk /path/to/game.apk argument (forwarded args after it go to apksim)
APK="${APKSIM_APK:-}"
typeset -a EXTRA_ARGS
while (( $# > 0 )); do
  case "$1" in
    --apk)
      APK="${2:-}"
      shift 2
      ;;
    --apk=*)
      APK="${1#--apk=}"
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

# Tunable low-resource defaults (override via env if desired)
export APKSIM_MAX_FPS="${APKSIM_MAX_FPS:-60}"
export APKSIM_MINIMIZED_FPS="${APKSIM_MINIMIZED_FPS:-15}"
export APKSIM_IDLE_FPS="${APKSIM_IDLE_FPS:-5}"
AUDIO_MODE="${APKSIM_AUDIO:-null}"
UNITY_CORES="${APKSIM_CPU_CORES:-2}"
ADB_ENABLE="${APKSIM_ADB:-1}"
ADB_PORT="${APKSIM_ADB_PORT:-5555}"
RAM_CACHE_ENABLE="${APKSIM_RAM_CACHE:-1}"
RAM_MNT="${APKSIM_RAM_MNT:-$HOME/.apksim/ramcache}"
SKIP_PATCH="${APKSIM_SKIP_PATCH:-0}"

# Apple Silicon core tier preference:
#   per-thread (default): pins heavy Unity/Render/Presenter threads to QOS_CLASS_BACKGROUND
#   (Performance/Efficiency cores) inside the SDL2/EGL shims while running the process at
#   nice +15 so SurfaceFlinger stays at 60 Hz with low jitter.
#   Set APKSIM_CPU_POLICY=background for strict process-wide background clamp, or none.
CPU_POLICY="${APKSIM_CPU_POLICY:-per-thread}"
export APKSIM_PREFER_PERF_CORES="${APKSIM_PREFER_PERF_CORES:-1}"

if ! command -v android >/dev/null 2>&1; then
  echo "[launch] 'android' CLI not found in PATH ($PATH)." >&2
  echo "[launch] Install Google Android CLI (with apksim pack) first." >&2
  exit 1
fi

# Auto-build native shims if missing or source files were updated
"$SCRIPT_DIR/build.sh"

# Install APK into apksim if not yet installed
if ! ls -d "$HOME/.apksim/run/$PKG/data/app/$PKG-"* >/dev/null 2>&1; then
  if [ -z "$APK" ]; then
    typeset -a found
    found=("$SCRIPT_DIR/${PKG}"*.apk(N) "$SCRIPT_DIR"/*.apk(N))
    if (( ${#found[@]} > 0 )); then
      APK="${found[1]}"
    fi
  fi
  if [ -z "$APK" ] || [ ! -f "$APK" ]; then
    echo "[launch] $PKG is not installed in apksim yet, and no APK was provided." >&2
    echo "[launch] Place your APK in $SCRIPT_DIR/ or run:" >&2
    echo "[launch]   APKSIM_APK=/path/to/azurlane.apk $0" >&2
    echo "[launch]   $0 --apk /path/to/azurlane.apk" >&2
    exit 1
  fi
  echo "[launch] Installing $APK into apksim..."
  ANDROID_CLI_APKSIM=1 android --no-metrics apksim -- install "$APK"
fi

# Ensure compatibility + CPU-core patches are applied (idempotent; skips cleanly if requested)
if [ "$SKIP_PATCH" != "1" ] && [ -f "$SCRIPT_DIR/patch_blhx_for_apksim.py" ]; then
  python3 "$SCRIPT_DIR/patch_blhx_for_apksim.py" --cores "$UNITY_CORES"
fi

# Start enhanced ADB bridge on 127.0.0.1:$ADB_PORT (fastcap screencap + input/wm + apksim adbd)
ADB_BRIDGE_PID=""
RAM_CACHE_ACTIVE=0
cleanup() {
  if [ -n "$ADB_BRIDGE_PID" ] && kill -0 "$ADB_BRIDGE_PID" 2>/dev/null; then
    kill "$ADB_BRIDGE_PID" 2>/dev/null || true
    wait "$ADB_BRIDGE_PID" 2>/dev/null || true
  fi
  if [ "$RAM_CACHE_ACTIVE" = "1" ]; then
    "$SCRIPT_DIR/apksim_ramcache.sh" stop || true
    RAM_CACHE_ACTIVE=0
  fi
}
trap cleanup EXIT INT TERM

if [ "$RAM_CACHE_ENABLE" = "1" ]; then
  if "$SCRIPT_DIR/apksim_ramcache.sh" start; then
    RAM_CACHE_ACTIVE=1
  fi
fi

if [ "$ADB_ENABLE" = "1" ]; then
  if ! lsof -iTCP:"$ADB_PORT" -sTCP:LISTEN -n -P >/dev/null 2>&1; then
    taskpolicy -c background -d default \
      python3 "$SCRIPT_DIR/apksim_adb_bridge.py" --instance "$PKG" --port "$ADB_PORT" &
    ADB_BRIDGE_PID=$!
  else
    echo "[launch] ADB port $ADB_PORT already listening; reusing existing bridge"
  fi
fi

typeset -a POLICY_CMD
if [ "$CPU_POLICY" = "none" ]; then
  POLICY_CMD=()
  export APKSIM_PREFER_PERF_CORES=0
elif [ "$CPU_POLICY" = "per-thread" ]; then
  POLICY_CMD=(nice -n 15)
else
  POLICY_CMD=(taskpolicy -c "$CPU_POLICY" -d default)
fi

typeset -a EXTRA_ENV
if [ "$RAM_CACHE_ACTIVE" = "1" ]; then
  EXTRA_ENV+=(
    TMPDIR="$RAM_MNT/tmp"
    XDG_CACHE_HOME="$RAM_MNT/xdg_cache"
    ANGLE_FEATURE_OVERRIDES_ENABLED="${ANGLE_FEATURE_OVERRIDES_ENABLED:-enableInMemoryMtlLibraryCache}"
  )
fi

"${POLICY_CMD[@]}" env \
  ANDROID_CLI_APKSIM=1 \
  APKSIM_MAX_FPS="$APKSIM_MAX_FPS" \
  APKSIM_MINIMIZED_FPS="$APKSIM_MINIMIZED_FPS" \
  APKSIM_IDLE_FPS="$APKSIM_IDLE_FPS" \
  APKSIM_PKG="$PKG" \
  APKSIM_FASTCAP_SOCK="$HOME/.apksim/run/$PKG/fastcap.sock" \
  DROIDSIM_SDL2_LIB="$SCRIPT_DIR/libapksim_sdl2_60hz.dylib" \
  DROIDSIM_GPU_LIBDIR="$SCRIPT_DIR/gpu_shim" \
  DROIDSIM_GPU_EGL="$SCRIPT_DIR/gpu_shim/libEGL.dylib" \
  GC_NPROCS="$UNITY_CORES" \
  GC_MARKERS="$UNITY_CORES" \
  GC_INITIAL_HEAP_SIZE=134217728 \
  DROIDSIM_VM_OPTIONS="-Xint -XX:ParallelGCThreads=$UNITY_CORES -XX:ConcGCThreads=1" \
  "${EXTRA_ENV[@]}" \
  android --no-metrics apksim -- run "$PKG" \
  --profile "$PROFILE" \
  --audio "$AUDIO_MODE" \
  --scale 1 \
  --fixed-size \
  --anr-timeout 0 \
  "${EXTRA_ARGS[@]}"
