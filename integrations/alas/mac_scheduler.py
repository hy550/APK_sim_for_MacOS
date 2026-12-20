"""
macOS scheduler orchestration & upstream-isolation layer for ALAS.

Consolidates macOS-specific emulator lifecycle (Google apksim, MuMu Pro,
BlueStacks Air), short-idle 5 FPS hysteresis, idle memory reclamation, and
kqueue-based zero-polling config watch in one module so `alas.py` stays thin
for low-conflict merges with upstream `LmeSzinc/AzurLaneAutoScript`.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import gc
import os
import select
import subprocess
import time
from typing import Callable, Optional

from module.base.decorator import del_cached_property
from module.device.env import IS_MACINTOSH
from module.exception import RequestHumanTakeover
from module.logger import logger

DEFAULT_MIN_QUIT_IDLE_SECONDS = 360.0
_REAL_TIME_SLEEP = time.sleep


def _clean_path(value) -> str:
    if not isinstance(value, str):
        return ''
    val = value.strip().replace('\n', '')
    if val in ('None', 'False', 'True'):
        return ''
    return val


def is_apksim_launch_path(path) -> bool:
    """True when EmulatorInfo.path explicitly points to an apksim launch script."""
    val = _clean_path(path)
    if not val:
        return False
    base = os.path.basename(val).lower()
    if not base.endswith('.sh'):
        return False
    return 'apksim' in val.lower() or 'azurlane' in base


def uses_mumu_lifecycle(config, is_mac: Optional[bool] = None) -> bool:
    mac = IS_MACINTOSH if is_mac is None else is_mac
    return bool(mac) and getattr(config, 'EmulatorInfo_Emulator', 'auto') == 'MuMuPlayer'


def uses_apksim_lifecycle(config, is_mac: Optional[bool] = None) -> bool:
    mac = IS_MACINTOSH if is_mac is None else is_mac
    if not mac:
        return False
    emulator = getattr(config, 'EmulatorInfo_Emulator', 'auto')
    if emulator == 'MuMuPlayer':
        return False
    if emulator == 'apksim':
        return True
    if emulator == 'auto' and is_apksim_launch_path(getattr(config, 'EmulatorInfo_path', None)):
        return True
    return False


def apksim_launch_script(config) -> Optional[str]:
    val = _clean_path(getattr(config, 'EmulatorInfo_path', None))
    return val or None


def resolve_min_quit_idle_seconds(default: float = DEFAULT_MIN_QUIT_IDLE_SECONDS) -> float:
    raw = os.environ.get('APKSIM_MIN_QUIT_IDLE_SECONDS', '').strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return max(0.0, float(default))


def emulator_lifecycle_enabled(script, is_mac: Optional[bool] = None) -> bool:
    """Validate the host instance before allowing automatic launch or quit."""
    mac = IS_MACINTOSH if is_mac is None else is_mac
    if script.config.Optimization_WhenTaskQueueEmpty != 'close_emulator':
        return False
    from module.device.connection_attr import ConnectionAttr
    from module.device.platform.bluestacks_air import is_bluestacks_air_serial

    serial = ConnectionAttr.revise_serial(str(script.config.Emulator_Serial))
    if script.uses_apksim_lifecycle():
        from module.device.platform.apksim_lifecycle import is_apksim_serial
        valid = is_apksim_serial(serial, launch_script=apksim_launch_script(script.config))
    elif script.uses_mumu_lifecycle():
        from module.device.platform.mumu_pro import current_mumu_serial, is_mumu_pro_serial
        try:
            serial = current_mumu_serial(serial)
        except (OSError, ValueError, KeyError):
            raise RequestHumanTakeover
        valid = is_mumu_pro_serial(serial)
    else:
        valid = is_bluestacks_air_serial(serial)
    if not mac or not valid:
        logger.critical('Quit Emulator requires a supported macOS emulator and its single configured instance')
        raise RequestHumanTakeover
    return True


def close_emulator_during_wait(script) -> None:
    """Quit without creating a Device (which would connect to the emulator)."""
    from module.device.platform.bluestacks_air import stop_bluestacks_air

    device = script.__dict__.get('device')
    if device is not None:
        device.release_during_wait()
        device.release_resource()
        del_cached_property(script, 'device')
    if script.uses_apksim_lifecycle():
        from module.device.platform.apksim_lifecycle import stop_apksim
        stopped = stop_apksim(
            package=getattr(script.config, 'Emulator_PackageName', None),
            launch_script=apksim_launch_script(script.config),
            serial=str(getattr(script.config, 'Emulator_Serial', '')),
        )
        script._apksim_just_started = False
    elif script.uses_mumu_lifecycle():
        from module.device.platform.mumu_pro import stop_mumu_pro
        stopped = stop_mumu_pro()
    else:
        stopped = stop_bluestacks_air()
    if not stopped:
        logger.critical('Emulator could not be stopped; request human takeover')
        raise RequestHumanTakeover
    script._emulator_login_required = True
    # Reclaim Python cyclic refs (e.g. unloaded OCR/image caches) on long idle
    gc.collect()


def should_keep_apksim_warm(script, task_next_run: Optional[datetime], now: Optional[datetime] = None) -> bool:
    """Keep apksim warm at 5 FPS when the next task is soon (avoids 60s cold reboot churn)."""
    if task_next_run is None or not script.uses_apksim_lifecycle():
        return False
    min_quit = resolve_min_quit_idle_seconds()
    if min_quit <= 0:
        return False
    cur = datetime.now() if now is None else now
    wait_s = (task_next_run - cur).total_seconds()
    if wait_s <= 0 or wait_s >= min_quit:
        return False
    from module.device.platform.apksim_lifecycle import apksim_running
    pkg = getattr(script.config, 'Emulator_PackageName', None)
    if not apksim_running(pkg):
        return False
    logger.info(
        f'[apksim] Short idle ({wait_s:.0f}s < {min_quit:.0f}s); '
        f'keeping apksim warm at 5 FPS instead of quitting'
    )
    return True


def handle_close_emulator_wait(script, task_next_run: Optional[datetime] = None) -> None:
    """Wait during close_emulator idle, using 5 FPS warm wait for short apksim gaps."""
    from module.base.resource import release_resources

    if should_keep_apksim_warm(script, task_next_run):
        release_resources()
        device = script.__dict__.get('device')
        if device is not None:
            device.release_during_wait()
        script.wait_until(task_next_run, watch_started=False, idle_restart=False)
        return

    if task_next_run is not None:
        logger.info('Quit emulator during wait')
    script.config.start_watching()
    script.close_emulator_during_wait()
    release_resources()
    target = task_next_run if task_next_run is not None else datetime.now() + timedelta(seconds=60)
    script.wait_until(target, watch_started=True, idle_restart=True)


def ensure_emulator_for_task(script) -> bool:
    """Wait for Android before connecting; return whether game login is needed."""
    from module.device.connection_attr import ConnectionAttr
    from module.device.platform.bluestacks_air import ensure_bluestacks_air_running

    connection = object.__new__(ConnectionAttr)
    serial = ConnectionAttr.revise_serial(str(script.config.Emulator_Serial))
    script.check_stop_event()
    if script.uses_apksim_lifecycle():
        from module.device.platform.apksim_lifecycle import ensure_apksim_running
        ready, started = ensure_apksim_running(
            connection.adb_binary, serial, script.config.Emulator_PackageName,
            stop_event=script.stop_event, launch_script=apksim_launch_script(script.config),
        )
    elif script.uses_mumu_lifecycle():
        from module.device.platform.mumu_pro import ensure_mumu_pro_running
        ready, started = ensure_mumu_pro_running(
            connection.adb_binary, serial, script.config.Emulator_PackageName,
            stop_event=script.stop_event,
        )
    else:
        ready, started = ensure_bluestacks_air_running(
            connection.adb_binary, serial, script.config.Emulator_PackageName,
            stop_event=script.stop_event,
        )
    script.check_stop_event()
    if not ready:
        logger.critical('Emulator did not become ready; request human takeover')
        raise RequestHumanTakeover
    if script.uses_apksim_lifecycle() and started:
        script._apksim_just_started = True
    serial_changed = False
    if script.uses_mumu_lifecycle():
        from module.device.platform.mumu_pro import current_mumu_serial
        active_serial = current_mumu_serial(serial)
        serial_changed = active_serial != script.config.Emulator_Serial
        if serial_changed:
            script.config.Emulator_Serial = active_serial
            logger.info(f'MuMu current Android address: {active_serial}')
    if started or serial_changed:
        device = script.__dict__.get('device')
        if device is not None:
            device.release_resource()
            del_cached_property(script, 'device')
    login_required = started or script._emulator_login_required
    if login_required:
        script.is_first_task = False
        script._emulator_login_required = False
    return login_required


def handle_apksim_restart(script) -> None:
    """Restart or log into a single-app apksim container cleanly."""
    from module.handler.login import LoginHandler

    if getattr(script, '_apksim_just_started', False):
        script._apksim_just_started = False
        logger.info('[apksim] Newly launched instance detected; logging in directly')
        LoginHandler(script.config, device=script.device).handle_app_login()
        script.config.task_delay(server_update=True)
        return

    from module.device.connection_attr import ConnectionAttr
    from module.device.platform.apksim_lifecycle import ensure_apksim_running, stop_apksim

    logger.hr('App restart (apksim)')
    pkg = script.config.Emulator_PackageName
    serial = ConnectionAttr.revise_serial(str(script.config.Emulator_Serial))
    launch_script = apksim_launch_script(script.config)
    device = script.__dict__.get('device')
    if device is not None:
        device.release_resource()
        del_cached_property(script, 'device')
    stop_apksim(package=pkg, launch_script=launch_script, serial=serial)
    connection = object.__new__(ConnectionAttr)
    ready, _ = ensure_apksim_running(
        connection.adb_binary, serial, pkg,
        stop_event=script.stop_event, launch_script=launch_script,
    )
    script.check_stop_event()
    if not ready:
        logger.critical('[apksim] Restart failed; request human takeover')
        raise RequestHumanTakeover
    _ = script.device
    script.device.config = script.config
    LoginHandler(script.config, device=script.device).handle_app_login()
    script.config.task_delay(server_update=True)


def handle_apksim_start(script) -> None:
    from module.device.platform.apksim_lifecycle import apksim_running
    from module.handler.login import LoginHandler

    if not apksim_running(script.config.Emulator_PackageName):
        script.ensure_emulator_for_task()
        script._apksim_just_started = False
        _ = script.device
        script.device.config = script.config
    LoginHandler(script.config, device=script.device).handle_app_login()


def recover_emulator_connection(script, is_mac: Optional[bool] = None) -> bool:
    """Recover a supported offline macOS emulator, including during Device init."""
    mac = IS_MACINTOSH if is_mac is None else is_mac
    if not mac or not script.config.Error_HandleError:
        return False
    from module.device.connection_attr import ConnectionAttr
    from module.device.platform.bluestacks_air import recover_disconnected_bluestacks_air

    connection = object.__new__(ConnectionAttr)
    serial = ConnectionAttr.revise_serial(str(script.config.Emulator_Serial))

    if script.uses_mumu_lifecycle():
        from module.device.platform.mumu_pro import current_mumu_serial, is_mumu_pro_serial
        script.check_stop_event()
        previous_serial = serial
        try:
            serial = current_mumu_serial(serial)
            if not is_mumu_pro_serial(serial):
                return False
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning(f'Cannot identify MuMu instance for recovery: {error}')
            return False
        try:
            state = subprocess.run(
                [connection.adb_binary, '-s', serial, 'get-state'],
                capture_output=True, text=True, check=False, timeout=5)
            if (state.returncode == 0 and state.stdout.strip() == 'device'
                    and serial == previous_serial):
                return False
        except (OSError, subprocess.SubprocessError) as error:
            logger.warning(f'MuMu connection check failed: {getattr(error, "stderr", None) or error}')
        logger.warning('MuMu Android disconnected; waiting for emulator recovery')
        try:
            script.ensure_emulator_for_task()
        except RequestHumanTakeover:
            return False
        device = script.__dict__.get('device')
        if device is not None:
            device.release_resource()
            del_cached_property(script, 'device')
        script.is_first_task = False
        return True

    if script.uses_apksim_lifecycle():
        from module.device.platform.apksim_lifecycle import (
            apksim_running, is_apksim_serial, stop_apksim,
        )
        script.check_stop_event()
        launch_script = apksim_launch_script(script.config)
        pkg = script.config.Emulator_PackageName
        if not is_apksim_serial(serial, launch_script=launch_script):
            return False
        if apksim_running(pkg):
            try:
                state = subprocess.run(
                    [connection.adb_binary, '-s', serial, 'get-state'],
                    capture_output=True, text=True, check=False, timeout=5)
                if state.returncode == 0 and state.stdout.strip() == 'device':
                    return False
            except (OSError, subprocess.SubprocessError) as error:
                logger.warning(f'apksim connection check failed: {getattr(error, "stderr", None) or error}')
        logger.warning('apksim disconnected; restarting apksim for recovery')
        stop_apksim(package=pkg, launch_script=launch_script, serial=serial)
        try:
            script.ensure_emulator_for_task()
        except RequestHumanTakeover:
            return False
        device = script.__dict__.get('device')
        if device is not None:
            device.release_resource()
            del_cached_property(script, 'device')
        script.is_first_task = False
        return True

    if not recover_disconnected_bluestacks_air(
            connection.adb_binary, serial, script.config.Emulator_PackageName):
        return False
    device = script.__dict__.get('device')
    if device is not None:
        device.release_resource()
        del_cached_property(script, 'device')
    return True


def enter_scheduler_guards(script, stack) -> None:
    """Attach macOS awake + emulator window minimizer guards for the scheduler loop."""
    from module.device.platform.mac_awake import keep_awake

    stack.enter_context(keep_awake())
    if script.uses_mumu_lifecycle():
        from module.device.platform.mumu_pro import keep_emulator_minimized
        stack.enter_context(keep_emulator_minimized(enabled=script.minimize_emulator_enabled))
    elif script.uses_apksim_lifecycle():
        from module.device.platform.apksim_lifecycle import keep_apksim_minimized
        pkg = getattr(script.config, 'Emulator_PackageName', None)
        stack.enter_context(keep_apksim_minimized(package=pkg, enabled=script.minimize_emulator_enabled))


def _resolve_config_filepath(config) -> Optional[str]:
    from module.config.config import AzurLaneConfig
    if not isinstance(config, AzurLaneConfig):
        return None
    name = getattr(config, 'config_name', None)
    if not name:
        return None
    from module.config.utils import filepath_config
    path = filepath_config(name)
    return path if os.path.isfile(path) else None


def wait_idle_slice(
    config,
    future: datetime,
    stop_event=None,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_slice: Optional[float] = None,
) -> bool:
    """
    Wait until config file changes, deadline arrives, or bounded slice elapses.

    Uses macOS kqueue EVFILT_VNODE on real config files for near-zero idle CPU
    wakeups and sub-millisecond reaction to WebUI config edits, falling back to
    `sleep_fn(5)` whenever `time.sleep` is mocked or config is in-memory.

    Returns:
        bool: True if a real on-disk config file change was detected.
    """
    if sleep_fn is not _REAL_TIME_SLEEP or not hasattr(select, 'kqueue'):
        sleep_fn(5)
        return False

    cfg_path = _resolve_config_filepath(config)
    if not cfg_path:
        sleep_fn(5)
        return False

    remaining = (future - datetime.now()).total_seconds()
    if remaining <= 0:
        return False

    if max_slice is None:
        max_slice = 15.0 if stop_event is not None else 60.0
    timeout = max(0.05, min(remaining, max_slice))

    try:
        orig_stat = os.stat(cfg_path)
    except OSError:
        sleep_fn(min(5.0, timeout))
        return False

    kq = None
    file_fd = -1
    dir_fd = -1
    try:
        kq = select.kqueue()
        o_evtonly = getattr(os, 'O_EVTONLY', os.O_RDONLY)
        file_fd = os.open(cfg_path, o_evtonly)
        parent_dir = os.path.dirname(os.path.abspath(cfg_path)) or '.'
        dir_fd = os.open(parent_dir, o_evtonly)

        fflags = (
            select.KQ_NOTE_WRITE
            | select.KQ_NOTE_EXTEND
            | select.KQ_NOTE_ATTRIB
            | select.KQ_NOTE_RENAME
            | select.KQ_NOTE_DELETE
        )
        changelist = [
            select.kevent(file_fd, filter=select.KQ_FILTER_VNODE,
                          flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR, fflags=fflags),
            select.kevent(dir_fd, filter=select.KQ_FILTER_VNODE,
                          flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                          fflags=select.KQ_NOTE_WRITE | select.KQ_NOTE_RENAME),
        ]
        events = kq.control(changelist, 4, timeout)
        if not events:
            return False
        # Brief coalesce so atomic replace / multi-write flush completes
        time.sleep(0.05)
        try:
            new_stat = os.stat(cfg_path)
        except OSError:
            return True
        return (
            new_stat.st_mtime_ns != orig_stat.st_mtime_ns
            or new_stat.st_ino != orig_stat.st_ino
            or new_stat.st_size != orig_stat.st_size
        )
    except OSError:
        sleep_fn(min(5.0, timeout))
        return False
    finally:
        if file_fd >= 0:
            try:
                os.close(file_fd)
            except OSError:
                pass
        if dir_fd >= 0:
            try:
                os.close(dir_fd)
            except OSError:
                pass
        if kq is not None:
            try:
                kq.close()
            except OSError:
                pass
