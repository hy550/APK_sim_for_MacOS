# ALAS macOS Integration (apksim Lifecycle + ANE OCR)

Optional, upstream-merge-friendly modules for integrating `apksim-azurlane-macos` with [AzurLaneAutoScript (ALAS)](https://github.com/LmeSzinc/AzurLaneAutoScript) on macOS Apple Silicon.

## Included Modules

| File | Target Location in ALAS | Purpose |
| --- | --- | --- |
| `apksim_idle.py` | `module/device/platform/apksim_idle.py` | Sends `IDLE <fps>` / `ACTIVE` over `fastcap.sock` during `wait_until`. |
| `apksim_lifecycle.py` | `module/device/platform/apksim_lifecycle.py` | On-demand launch via `launch_azurlane.sh`, readiness polling, 15s Dock auto-minimize, and clean quit + RAM disk unmount. |
| `mac_scheduler.py` | `module/device/platform/mac_scheduler.py` | Single delegation layer keeping `alas.py` minimal for upstream merges: `EmulatorInfo.path` detection (zero `args.json`/`i18n` edits), short-idle 5 FPS hysteresis (`APKSIM_MIN_QUIT_IDLE_SECONDS=360`), `gc.collect()` on long idle, and `kqueue` event-driven config watch. |
| `ocr_ane/ane_ocr.py` | `module/ocr/ane_ocr.py` | CoreML / Apple Neural Engine OCR backend (`ALAS_OCR_BACKEND=ane`). |
| `ocr_ane/alas_ane_vision.swift` | `dev_tools/ocr_ane/alas_ane_vision.swift` | Native Swift CoreML helper executable for Python 3.8 venvs. |
| `ocr_ane/build_ane_models.py` | `dev_tools/ocr_ane/build_ane_models.py` | Converts ALAS CNOCR models to `.mlmodelc` compiled for ANE. |

## Recommended ALAS Configuration

In `config/alas.json` (uses only standard upstream fields — no schema edits needed):

```json
{
  "Alas": {
    "Emulator": {
      "Serial": "127.0.0.1:5555",
      "PackageName": "com.tencent.tmgp.bilibili.blhx",
      "ScreenshotMethod": "ADB",
      "ControlMethod": "ADB"
    },
    "EmulatorInfo": {
      "Emulator": "auto",
      "name": null,
      "path": "/path/to/apksim-azurlane-macos/launch_azurlane.sh"
    },
    "Optimization": {
      "TaskHoardingDuration": 25,
      "WhenTaskQueueEmpty": "close_emulator",
      "MinimizeEmulatorWindow": true
    }
  }
}
```

Environment variables (e.g. in `.local/alas-env.json`):

```json
{
  "APKSIM_LAUNCH_SCRIPT": "/path/to/apksim-azurlane-macos/launch_azurlane.sh",
  "APKSIM_MINIMIZE_DELAY": "15",
  "APKSIM_MIN_QUIT_IDLE_SECONDS": "360",
  "APKSIM_IDLE_FPS": "5",
  "APKSIM_ADB_PORT": "5555",
  "ALAS_OCR_BACKEND": "ane"
}
```

## Thin `alas.py` Delegation Hooks

To keep upstream merges clean, delegate these methods in `alas.py` to `module.device.platform.mac_scheduler`:
- `loop()` → `enter_scheduler_guards(self, stack)`
- `uses_apksim_lifecycle()` / `emulator_lifecycle_enabled()` / `ensure_emulator_for_task()` / `close_emulator_during_wait()`
- `get_next_task()` `close_emulator` & empty-queue branches → `handle_close_emulator_wait(self, task.next_run)`
- `restart()` / `start()` → `handle_apksim_restart(self)` / `handle_apksim_start(self)`
- `recover_bluestacks_air_connection()` → `recover_emulator_connection(self, is_mac=IS_MACINTOSH)`
- `wait_until()` sleep slice → `wait_idle_slice(self.config, future, stop_event=self.stop_event, sleep_fn=time.sleep)`
