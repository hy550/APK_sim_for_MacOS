# apksim-azurlane-macos

Optimized runtime shims, RAM disk cache manager, enhanced ADB bridge, and ALAS / Apple Neural Engine (ANE) integrations for running **Azur Lane (碧蓝航线)** on **Google Android CLI `apksim` (`droidsim`)** on **macOS Apple Silicon**.

> **Disclaimer**: This repository contains **only** optimization shims, scripts, and integration code. It does **not** include any game APK, game assets, or Google's proprietary `apksim` binaries. Supply your own legally obtained APK and install Google Android CLI (`apksim`) separately.

---

## Key Features & Optimizations

| Layer | Optimization | Highlights |
| --- | --- | --- |
| **Rendering / GPU** | [apksim_gpu_opt.c](apksim_gpu_opt.c) + [apksim_sdl2_shim.m](apksim_sdl2_shim.m) | V3 **1 Metal CommandBuffer/frame** pipeline (Unity renders directly into a 4-slot `IOSurface` ring presented to `CALayer` with hardware Y-flip); Zero-GPU Flinger fast path with seamless ANGLE fallback for Android WebView / dialogs (e.g., QQ login); TBDR depth/stencil invalidation. |
| **Frame Pacing (1% Low)** | [apksim_sdl2_shim.m](apksim_sdl2_shim.m) + [apksim_gpu_opt.c](apksim_gpu_opt.c) | Direct Unity → `CALayer` immediate presentation + self-centering 3 ms fixed-phase micro-pacer + Flinger Mach `THREAD_TIME_CONSTRAINT_POLICY` + dynamic `NSActivityLatencyCritical` when visible (1% low FPS boosted from ~29 FPS → ~53 FPS at zero extra power). |
| **Adaptive FPS & Power** | [apksim_sdl2_shim.m](apksim_sdl2_shim.m) | `60 FPS` visible → auto-throttles to `15 FPS` + App Nap when minimized/hidden → `5 FPS` during automation idle wait (`fastcap.sock` `IDLE`/`ACTIVE`/`MINIMIZE`/`HIDE`/`RESTORE`). |
| **CPU Core Tiering** | [launch_azurlane.sh](launch_azurlane.sh) + [patch_blhx_for_apksim.py](patch_blhx_for_apksim.py) | Caps Unity/GC to 2 cores; pins heavy Unity/Render/Presenter threads to `QOS_CLASS_BACKGROUND` (Apple Silicon Performance/Efficiency cores, staying off Super cores) with `nice +15`. |
| **Runaway Fork Guard** | [apksim_sdl2_shim.m](apksim_sdl2_shim.m) | `pthread_atfork` resets fatal crash signals (`SIGSEGV`/`SIGBUS`/`SIGABRT`, etc.) to `SIG_DFL` in forked children, preventing Bugly/Java `fork()` children from spinning inside `libunity.so`'s `libunwindstack` at 100% Super-core CPU (+10–13 W). |
| **Disk I/O / SSD Wear** | [apksim_ramcache.sh](apksim_ramcache.sh) | Unprivileged 512 MB hidden macOS HFS+ RAM disk (`nobrowse,noatime`) for SHM, WebView ephemeral caches, `UnityShaderCache`, and SDK telemetry DBs; selectively persists account DBs & compiled shaders back to SSD on exit (WebView cookies/prefs remain on SSD). |
| **ADB & Zero-Copy Capture** | [apksim_adb_bridge.py](apksim_adb_bridge.py) | Proxies `127.0.0.1:5555` to `apksim adbd` while adding `wm size/density`, `input`, `dumpsys display`, and zero-copy `fastcap.sock` (`PNG0` / `RGBA`) `screencap` (~45 ms end-to-end, ~99.9% lower capture CPU). |
| **ALAS & ANE OCR** | [integrations/alas/](integrations/alas/README.md) | Upstream-safe macOS scheduler glue: auto-launch on due task, 15s Dock auto-minimize, short-idle 5 FPS hysteresis, graceful idle quit (0 processes / 0 MB RAM disk), `kqueue` event-driven wait, and Apple Neural Engine (ANE) OCR backend. |

---

## Prerequisites

1. **macOS on Apple Silicon** (tested on Apple M5 Pro, macOS 26/27).
2. **Xcode Command Line Tools** (`clang`, `codesign`):
   ```zsh
   xcode-select --install
   ```
3. **Google Android CLI with `apksim` pack** installed (`android` binary in `$PATH`, pack under `~/.android/cli/packs/*/apksim`).
4. **Android `adb`** (Android SDK Platform-Tools in `$HOME/Library/Android/sdk/platform-tools` or `$PATH`).
5. **Your own Azur Lane APK** (e.g., `com.tencent.tmgp.bilibili.blhx` v9803 for the compatibility patcher; other versions/APKs can run with `APKSIM_SKIP_PATCH=1`).

---

## Quick Start

### 1. Build Native Shims

`build.sh` automatically discovers your locally installed Google `apksim` pack and compiles + ad-hoc signs the three shims (`libapksim_sdl2_60hz.dylib`, `gpu_shim/libEGL.dylib`, `gpu_shim/libGLESv2.dylib`):

```zsh
./build.sh
```

> Re-run `./build.sh --force` whenever you upgrade your Google `apksim` pack version.

### 2. Install APK & Launch

Pass your APK on first launch (or place it inside this directory — `*.apk` is git-ignored):

```zsh
./launch_azurlane.sh --apk /path/to/com.tencent.tmgp.bilibili.blhx_9803.apk
```

Subsequent launches reuse the installed instance automatically:

```zsh
./launch_azurlane.sh
```

### 3. Verify Runtime & ADB

```zsh
# Check ADB connection & display metrics (1280x720 @ 80dpi)
adb connect 127.0.0.1:5555
adb -s 127.0.0.1:5555 shell wm size

# Query live FPS / minimized state via fastcap.sock
python3 -c '
import os, socket
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect(os.path.expanduser("~/.apksim/run/com.tencent.tmgp.bilibili.blhx/fastcap.sock"))
s.sendall(b"STATUS\n")
print(s.recv(256).decode().strip())
'
```

---

## Configuration Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `APKSIM_APK` | *(auto)* | Path to APK file used on first install (or pass `--apk <path>`). |
| `APKSIM_PKG` | `com.tencent.tmgp.bilibili.blhx` | Android package name. |
| `APKSIM_MAX_FPS` | `60` | Visible window FPS ceiling. |
| `APKSIM_MINIMIZED_FPS` | `15` | Auto-throttled FPS when window is minimized/hidden. |
| `APKSIM_IDLE_FPS` | `5` | Ultra-low FPS requested via `fastcap.sock` `IDLE` command. |
| `APKSIM_AUDIO` | `null` | Audio backend (`null` for lowest CPU/power, or `auto` for sound). |
| `APKSIM_CPU_CORES` | `2` | Unity/Boehm/ART worker core count cap. |
| `APKSIM_CPU_POLICY` | `per-thread` | `per-thread` (`nice +15` + background QoS), `background`, or `none`. |
| `APKSIM_ADB` / `APKSIM_ADB_PORT` | `1` / `5555` | Enable enhanced ADB bridge and TCP port. |
| `APKSIM_RAM_CACHE` / `APKSIM_RAM_CACHE_MB` | `1` / `512` | Enable hidden macOS RAM disk and size in MB. |
| `APKSIM_SKIP_PATCH` | `0` | Set to `1` to skip `patch_blhx_for_apksim.py` (for non-v9803 APKs). |
| `APKSIM_HOST_LIBDIR` | *(auto)* | Override auto-detected `~/.android/cli/packs/*/apksim/lib/apksim/host/lib64`. |

---

## `fastcap.sock` Control Protocol

Unix domain socket at `~/.apksim/run/<pkg>/fastcap.sock` accepts single-line ASCII commands:

- `STATUS` — Returns `fps=... max=... min=... idle=... minimized=... uframes=... pframes=...`
- `MINIMIZE` / `HIDE` / `RESTORE` — Native Cocoa window minimize/hide/restore (no Accessibility permissions required)
- `IDLE [fps]` / `ACTIVE` — Enter or leave ultra-low idle FPS cap
- `PNG0` / `RGBA` — Zero-copy NEON-accelerated IOSurface frame capture (used automatically by `apksim_adb_bridge.py`)
- `FRAMETIMES` / `RESET_FT` — Lock-free frametime telemetry ring for 1% low profiling

---

## ALAS & Apple Neural Engine (ANE) Integration

See [integrations/alas/README.md](integrations/alas/README.md) for wiring:
- Automatic `apksim` launch on due scheduler tasks + 15s Dock minimize + 5 FPS short-idle hysteresis + clean idle quit;
- Apple Silicon ANE CoreML OCR backend (~0.28 ms/crop).

---

## License

This project is licensed under the **GNU General Public License v3.0** — see [LICENSE](LICENSE) for details.
