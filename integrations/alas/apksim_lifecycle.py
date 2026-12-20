"""
Google apksim lifecycle & auto-minimize controller for macOS.

Provides automatic on-demand launch (via launch_azurlane.sh), readiness polling
(apksim_engine + fastcap.sock + ADB bridge), delayed auto-minimize (default 15s
after apksim_engine start via fastcap.sock MINIMIZE/HIDE -> 15 FPS throttle),
and graceful quit on idle (apksim ctl quit + RAM disk persistence/unmount).
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Callable, Optional, Tuple

import psutil

from module.device.platform.apksim_idle import send_apksim_cmd
from module.logger import logger

DEFAULT_LAUNCH_SCRIPT = os.path.expanduser('~/apksim-azurlane-macos/launch_azurlane.sh')
DEFAULT_PACKAGE = 'com.tencent.tmgp.bilibili.blhx'
DEFAULT_MINIMIZE_DELAY = 15.0
DEFAULT_ADB_PORT = 5555
DEFAULT_START_RETRIES = 1
LOCAL_HOSTS = {'127.0.0.1', 'localhost'}

_lifecycle_lock = threading.RLock()
_minimized_pid: Optional[int] = None
_last_minimize_error: Optional[str] = None


class StartCancelled(Exception):
    pass


def resolve_launch_script(launch_script: Optional[str] = None) -> str:
    for cand in (launch_script, os.environ.get('APKSIM_LAUNCH_SCRIPT', ''), DEFAULT_LAUNCH_SCRIPT):
        if isinstance(cand, str):
            val = cand.strip()
            if val and val not in ('None', 'False', 'True'):
                return os.path.expanduser(val)
    return DEFAULT_LAUNCH_SCRIPT


def resolve_package(package: Optional[str] = None) -> str:
    for cand in (package, os.environ.get('APKSIM_PKG', ''), DEFAULT_PACKAGE):
        if isinstance(cand, str):
            val = cand.strip()
            if val and val not in ('auto', 'None', 'False', 'True'):
                return val
    return DEFAULT_PACKAGE


def resolve_minimize_delay(delay: Optional[float] = None) -> float:
    if delay is not None:
        return max(0.0, float(delay))
    raw = os.environ.get('APKSIM_MINIMIZE_DELAY', '').strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_MINIMIZE_DELAY


def _resolve_ramcache_mount() -> str:
    return os.path.expanduser(os.environ.get('APKSIM_RAM_MNT', '~/.apksim/ramcache'))


def _resolve_ramcache_script(launch_script: Optional[str] = None) -> str:
    script = resolve_launch_script(launch_script)
    return str(Path(script).resolve().parent / 'apksim_ramcache.sh')


def _resolve_android_cli() -> str:
    found = shutil.which('android')
    if found:
        return found
    candidate = os.path.expanduser('~/.local/bin/android')
    if os.path.exists(candidate):
        return candidate
    return 'android'


def _parse_local_port(serial: str) -> Optional[int]:
    if not isinstance(serial, str) or ':' not in serial:
        return None
    host, _, port_str = serial.rpartition(':')
    if host not in LOCAL_HOSTS:
        return None
    try:
        port = int(port_str)
    except ValueError:
        return None
    return port if 1 <= port <= 65535 else None


def _default_adb_port() -> int:
    raw = os.environ.get('APKSIM_ADB_PORT', '').strip()
    if raw:
        try:
            port = int(raw)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    return DEFAULT_ADB_PORT


def is_apksim_serial(serial: str, launch_script: Optional[str] = None) -> bool:
    if _parse_local_port(serial) is None:
        return False
    script = resolve_launch_script(launch_script)
    return os.path.isfile(script)


def _find_engine_procs_split(package: Optional[str] = None) -> Tuple[list, list]:
    pkg = resolve_package(package) if package else None
    primary = []
    secondary = []
    for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'status', 'create_time']):
        try:
            info = proc.info
            if info.get('status') == psutil.STATUS_ZOMBIE:
                continue
            name = info.get('name') or ''
            cmdline = info.get('cmdline') or []
            is_engine = (name == 'apksim_engine') or (
                bool(cmdline) and os.path.basename(cmdline[0]) == 'apksim_engine'
            )
            if not is_engine:
                continue
            joined = ' '.join(cmdline) if cmdline else ''
            if pkg and '--run=' in joined and f'--run={pkg}' not in joined:
                continue
            if '--run=' in joined:
                primary.append(proc)
            else:
                secondary.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return primary, secondary


def _find_all_apksim_engine_procs(package: Optional[str] = None) -> list:
    primary, secondary = _find_engine_procs_split(package)
    return primary + secondary


def _find_apksim_engine_proc(package: Optional[str] = None) -> Optional[psutil.Process]:
    procs = _find_all_apksim_engine_procs(package)
    return procs[0] if procs else None


def _find_bridge_procs(port: Optional[int] = None) -> list:
    matches = []
    port_str = str(port) if port is not None else None
    for proc in psutil.process_iter(['pid', 'cmdline', 'status']):
        try:
            info = proc.info
            if info.get('status') == psutil.STATUS_ZOMBIE:
                continue
            cmdline = info.get('cmdline') or []
            if not any('apksim_adb_bridge.py' in arg for arg in cmdline):
                continue
            if port_str is not None and '--port' in cmdline:
                idx = cmdline.index('--port')
                if idx + 1 < len(cmdline) and cmdline[idx + 1] != port_str:
                    continue
            matches.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return matches


def _find_launch_procs(launch_script: Optional[str] = None) -> list:
    target_name = os.path.basename(resolve_launch_script(launch_script))
    matches = []
    for proc in psutil.process_iter(['pid', 'cmdline', 'status']):
        try:
            info = proc.info
            if info.get('status') == psutil.STATUS_ZOMBIE:
                continue
            cmdline = info.get('cmdline') or []
            if any(os.path.basename(arg) == target_name for arg in cmdline):
                matches.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return matches


def _ramcache_mounted() -> bool:
    mnt = _resolve_ramcache_mount()
    return os.path.isdir(mnt) and os.path.ismount(mnt)


def apksim_running(package: Optional[str] = None) -> bool:
    return _find_apksim_engine_proc(package) is not None


def _check_cancel(stop_event) -> None:
    if stop_event is not None and stop_event.is_set():
        raise StartCancelled


def _sleep(seconds: float, stop_event=None) -> None:
    if stop_event is not None:
        if stop_event.wait(seconds):
            raise StartCancelled
    else:
        time.sleep(seconds)


def _run(args, deadline: float, env=None, check: bool = True) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired(args, 0)
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        check=check,
        timeout=min(remaining, 10.0),
        env=env,
    )
    return result.stdout.strip()


def _parse_status_kv(resp: Optional[str]) -> dict:
    if not resp:
        return {}
    out = {}
    for token in resp.split():
        if '=' in token:
            k, v = token.split('=', 1)
            out[k] = v
    return out


def _ready(adb_binary: str, serial: str, package: str, deadline: float, stop_event=None) -> bool:
    _check_cancel(stop_event)
    if not apksim_running(package):
        return False
    status = _parse_status_kv(send_apksim_cmd('STATUS', package_name=package, timeout=1.0))
    if not status:
        return False
    try:
        uframes = int(status.get('uframes', '0'))
        pframes = int(status.get('pframes', '0'))
    except ValueError:
        return False
    # Skip initial ~24-29 black SDL VSync calibration frames so Device init gets a real frame;
    # still allow pframes >= 35 for non-Unity screens (e.g. QQ WebView login dialog).
    if uframes <= 0 and pframes < 35:
        return False

    try:
        _check_cancel(stop_event)
        _run([adb_binary, 'connect', serial], deadline, check=False)
        _check_cancel(stop_event)
        state = _run([adb_binary, '-s', serial, 'get-state'], deadline, check=False)
        if state != 'device':
            return False
        _check_cancel(stop_event)
        boot = _run([adb_binary, '-s', serial, 'shell', 'getprop', 'sys.boot_completed'], deadline, check=False)
        if boot.strip() != '1':
            return False
        _check_cancel(stop_event)
        pkg_path = _run([adb_binary, '-s', serial, 'shell', 'pm', 'path', package], deadline, check=False)
        return 'package:' in pkg_path
    except (OSError, subprocess.SubprocessError):
        return False


def _clean_launch_env(port: int) -> dict:
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONNOUSERSITE', 'VIRTUAL_ENV', 'ALAS_OCR_BACKEND', 'ALAS_OCR_CAPTURE'):
        env.pop(key, None)
    home = os.path.expanduser('~')
    base_parts = [
        f'{home}/.local/bin',
        f'{home}/Library/Android/sdk/platform-tools',
        '/opt/homebrew/bin',
        '/usr/local/bin',
        '/usr/bin',
        '/bin',
        '/usr/sbin',
        '/sbin',
    ]
    existing = [p for p in env.get('PATH', '').split(':') if p and '/.local/env/bin' not in p]
    merged = []
    for p in base_parts + existing:
        if p not in merged:
            merged.append(p)
    env['PATH'] = ':'.join(merged)
    env['APKSIM_ADB_PORT'] = str(port)
    return env


def _resolve_launch_log_path(package: str) -> Path:
    log_dir = Path('./log')
    if log_dir.is_dir():
        return log_dir / 'apksim_launch.log'
    run_dir = Path(os.path.expanduser(f'~/.apksim/run/{package}'))
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir / 'launch.log'


def _preserve_crashed_launch_log(package: str) -> Optional[Path]:
    log_path = _resolve_launch_log_path(package)
    if not log_path.is_file():
        return None
    backup = log_path.with_name(f'{log_path.stem}.crash{log_path.suffix}')
    try:
        shutil.copy2(log_path, backup)
        return backup
    except OSError:
        return None


def _spawn_apksim(script_path: str, package: str, port: int) -> subprocess.Popen:
    log_path = _resolve_launch_log_path(package)
    env = _clean_launch_env(port)
    with open(log_path, 'wb') as log_fp:
        proc = subprocess.Popen(
            ['/bin/zsh', script_path],
            stdin=subprocess.DEVNULL,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    return proc


def _terminate_procs(procs: list, timeout: float = 3.0) -> None:
    if not procs:
        return
    for proc in procs:
        try:
            proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    _, alive = psutil.wait_procs(procs, timeout=timeout)
    for proc in alive:
        try:
            proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if alive:
        psutil.wait_procs(alive, timeout=2.0)


def _cleanup_orphan_state(port: int, launch_script: Optional[str] = None) -> None:
    bridges = _find_bridge_procs(port)
    if bridges:
        logger.info(f'[apksim] Cleaning up {len(bridges)} orphaned ADB bridge process(es) on port {port}')
        _terminate_procs(bridges, timeout=2.0)
    if _ramcache_mounted():
        ramcache_script = _resolve_ramcache_script(launch_script)
        if os.path.isfile(ramcache_script):
            logger.info('[apksim] Cleaning up orphaned RAM disk before launch')
            subprocess.run(
                ['/bin/zsh', ramcache_script, 'stop'],
                capture_output=True, text=True, check=False, timeout=15,
            )


def _ensure_apksim_running(
    adb_binary: str,
    serial: str,
    package: str,
    boot_timeout: float = 90,
    stop_event=None,
    launch_script: Optional[str] = None,
    max_retries: int = DEFAULT_START_RETRIES,
) -> Tuple[bool, bool]:
    global _minimized_pid, _last_minimize_error
    pkg = resolve_package(package)
    port = _parse_local_port(serial) or _default_adb_port()
    script_path = resolve_launch_script(launch_script)
    retries = max(0, int(max_retries))
    started = False

    try:
        attempt = 0
        while True:
            _check_cancel(stop_event)
            deadline = time.monotonic() + boot_timeout
            launcher_proc = None

            if not apksim_running(pkg):
                if not os.path.isfile(script_path):
                    logger.warning(f'[apksim] Launch script not found: {script_path}')
                    return False, False
                _check_cancel(stop_event)
                if not _find_launch_procs(script_path):
                    _cleanup_orphan_state(port, script_path)
                logger.info(f'[apksim] Starting apksim via {script_path} (serial={serial}, pkg={pkg})')
                launcher_proc = _spawn_apksim(script_path, pkg, port)
                started = True
                _minimized_pid = None
                _last_minimize_error = None
            else:
                logger.info(f'[apksim] Reusing running apksim instance ({pkg})')

            start_mono = time.monotonic()
            should_retry = False
            while True:
                if _ready(adb_binary, serial, pkg, deadline, stop_event):
                    elapsed = time.monotonic() - start_mono
                    logger.info(f'[apksim] Ready in {elapsed:.1f}s (serial={serial}, started={started})')
                    return True, started
                if launcher_proc is not None and launcher_proc.poll() is not None and not apksim_running(pkg):
                    logger.warning(f'[apksim] Launch script exited prematurely with code {launcher_proc.returncode}')
                    if attempt < retries:
                        backup = _preserve_crashed_launch_log(pkg)
                        if backup is not None:
                            logger.info(f'[apksim] Preserved crashed launch log to {backup}')
                        attempt += 1
                        logger.warning(
                            f'[apksim] Retrying launch (attempt {attempt + 1}/{retries + 1}) after cleanup'
                        )
                        _cleanup_orphan_state(port, script_path)
                        _sleep(2.0, stop_event)
                        should_retry = True
                        break
                    return False, started
                if time.monotonic() >= deadline:
                    logger.warning(f'[apksim] Timed out waiting for readiness after {boot_timeout}s')
                    return False, started
                _sleep(min(1.0, max(0.1, deadline - time.monotonic())), stop_event)

            if not should_retry:
                return False, started
    except StartCancelled:
        logger.info('[apksim] Startup cancelled by stop request')
        return False, False
    except OSError as error:
        logger.warning(f'[apksim] Failed to launch apksim: {error}')
        return False, False


def ensure_apksim_running(
    adb_binary: str,
    serial: str,
    package: str,
    boot_timeout: float = 90,
    stop_event=None,
    launch_script: Optional[str] = None,
    max_retries: int = DEFAULT_START_RETRIES,
) -> Tuple[bool, bool]:
    with _lifecycle_lock:
        return _ensure_apksim_running(
            adb_binary, serial, package,
            boot_timeout=boot_timeout, stop_event=stop_event,
            launch_script=launch_script, max_retries=max_retries,
        )


def _stop_apksim(
    package: Optional[str] = None,
    quit_timeout: float = 30,
    launch_script: Optional[str] = None,
    serial: Optional[str] = None,
) -> bool:
    global _minimized_pid, _last_minimize_error
    pkg = resolve_package(package)
    port = _parse_local_port(serial) if serial else _default_adb_port()
    deadline = time.monotonic() + quit_timeout

    if not apksim_running(pkg) and not _find_bridge_procs(port) and not _ramcache_mounted():
        _minimized_pid = None
        return True

    logger.info(f'[apksim] Stopping apksim ({pkg})')
    if apksim_running(pkg):
        android_cli = _resolve_android_cli()
        env = _clean_launch_env(port)
        env['ANDROID_CLI_APKSIM'] = '1'
        try:
            _run(
                [android_cli, '--no-metrics', 'apksim', '--', 'ctl', pkg, 'quit'],
                min(deadline, time.monotonic() + 8.0),
                env=env,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            logger.warning(f'[apksim] Graceful ctl quit failed: {error}')

        graceful_end = min(deadline, time.monotonic() + 8.0)
        primary_gone_at: Optional[float] = None
        while time.monotonic() < graceful_end:
            primary, secondary = _find_engine_procs_split(pkg)
            if not primary and not secondary and not _find_launch_procs(launch_script) and not _ramcache_mounted():
                break
            if not primary:
                if primary_gone_at is None:
                    primary_gone_at = time.monotonic()
                elif secondary and (time.monotonic() - primary_gone_at) >= 1.2:
                    # Main --run= engine already exited; don't stall waiting on orphan helper children
                    break
            time.sleep(0.3)

    # Fallback terminate if any apksim_engine (or forked child) is still alive
    remaining_engines = _find_all_apksim_engine_procs(pkg)
    if remaining_engines and time.monotonic() < deadline:
        pids = ', '.join(str(p.pid) for p in remaining_engines)
        logger.info(f'[apksim] Cleaning up remaining apksim_engine process(es) (pid={pids})')
        _terminate_procs(remaining_engines, timeout=min(4.0, max(1.0, deadline - time.monotonic())))
        # Give launch_azurlane.sh cleanup trap a moment to persist & unmount RAM disk
        trap_end = min(deadline, time.monotonic() + 4.0)
        while time.monotonic() < trap_end:
            if not _find_launch_procs(launch_script) and not _ramcache_mounted():
                break
            time.sleep(0.25)

    # Safety-net cleanup if bridge or RAM disk remained after apksim_engine exited
    if not apksim_running(pkg):
        # If launch_azurlane.sh is still running its EXIT cleanup trap, let it finish first
        if _find_launch_procs(launch_script):
            trap_end = min(deadline, time.monotonic() + 8.0)
            while time.monotonic() < trap_end:
                if not _find_launch_procs(launch_script) and not _ramcache_mounted():
                    break
                time.sleep(0.3)
        bridges = _find_bridge_procs(port)
        if bridges:
            _terminate_procs(bridges, timeout=2.0)
        if _ramcache_mounted():
            ramcache_script = _resolve_ramcache_script(launch_script)
            if os.path.isfile(ramcache_script):
                logger.info('[apksim] Persisting & unmounting RAM disk')
                subprocess.run(
                    ['/bin/zsh', ramcache_script, 'stop'],
                    capture_output=True, text=True, check=False, timeout=15,
                )

    _minimized_pid = None
    _last_minimize_error = None
    stopped = not apksim_running(pkg) and not _ramcache_mounted()
    if stopped:
        logger.info('[apksim] Stopped cleanly (0 processes, RAM disk unmounted)')
    else:
        logger.warning('[apksim] Failed to stop cleanly within timeout')
    return stopped


def stop_apksim(
    package: Optional[str] = None,
    quit_timeout: float = 30,
    launch_script: Optional[str] = None,
    serial: Optional[str] = None,
) -> bool:
    with _lifecycle_lock:
        return _stop_apksim(
            package=package, quit_timeout=quit_timeout,
            launch_script=launch_script, serial=serial,
        )


def _is_pid_same_engine(pid: int) -> bool:
    try:
        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False
        return proc.name() == 'apksim_engine'
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return False


def _wait_minimized_status(package: str, timeout: float = 1.2) -> bool:
    end = time.monotonic() + timeout
    while True:
        status = _parse_status_kv(send_apksim_cmd('STATUS', package_name=package, timeout=0.5))
        if status.get('minimized') == '1':
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.2)


def _osascript_hide_pid(pid: int) -> bool:
    script = (
        'tell application "System Events" to '
        f'set visible of (first process whose unix id is {pid}) to false'
    )
    try:
        result = subprocess.run(
            ['/usr/bin/osascript', '-e', script],
            capture_output=True, text=True, check=False, timeout=5,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def minimize_apksim_window(package: Optional[str] = None, delay: Optional[float] = None) -> int:
    """
    Minimize the apksim window once per apksim_engine PID after it has been
    running for at least `delay` seconds (default 15s). Never raises.
    """
    global _minimized_pid, _last_minimize_error
    if not _lifecycle_lock.acquire(blocking=False):
        return 0
    try:
        # O(1) fast path: already minimized this live PID
        if _minimized_pid is not None:
            if _is_pid_same_engine(_minimized_pid):
                return 0
            _minimized_pid = None

        pkg = resolve_package(package)
        proc = _find_apksim_engine_proc(pkg)
        if proc is None:
            return 0

        min_age = resolve_minimize_delay(delay)
        try:
            elapsed = time.time() - proc.create_time()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return 0
        if elapsed < min_age:
            return 0

        status = _parse_status_kv(send_apksim_cmd('STATUS', package_name=pkg, timeout=0.5))
        if not status:
            return 0
        if status.get('minimized') == '1':
            _minimized_pid = proc.pid
            _last_minimize_error = None
            return 0
        # On slow SDK network retries, wait until Unity renders its first frame
        # (uframes > 0) before minimizing so SplashActivity -> MainActivity init completes cleanly.
        try:
            uframes = int(status.get('uframes', '1'))
        except ValueError:
            uframes = 1
        if uframes <= 0 and elapsed < min_age + 30.0:
            return 0

        resp = send_apksim_cmd('MINIMIZE', package_name=pkg, timeout=1.0)
        if resp and resp.startswith('OK') and _wait_minimized_status(pkg, timeout=1.2):
            _minimized_pid = proc.pid
            _last_minimize_error = None
            logger.info(f'[apksim] Minimized window to Dock (pid={proc.pid}, after {elapsed:.1f}s -> 15 FPS)')
            return 1

        # Fallback 1: native NSApplication hide via fastcap.sock (works even if miniaturize is blocked)
        resp = send_apksim_cmd('HIDE', package_name=pkg, timeout=1.0)
        if resp and resp.startswith('OK') and _wait_minimized_status(pkg, timeout=1.0):
            _minimized_pid = proc.pid
            _last_minimize_error = None
            logger.info(f'[apksim] Hid window via native fallback (pid={proc.pid}, after {elapsed:.1f}s -> 15 FPS)')
            return 1

        # Fallback 2: System Events hide by PID
        if _osascript_hide_pid(proc.pid) and _wait_minimized_status(pkg, timeout=1.0):
            _minimized_pid = proc.pid
            _last_minimize_error = None
            logger.info(f'[apksim] Hid window via System Events (pid={proc.pid}, after {elapsed:.1f}s -> 15 FPS)')
            return 1

        msg = f'Unable to minimize apksim window (pid={proc.pid})'
        if msg != _last_minimize_error:
            _last_minimize_error = msg
            logger.warning(f'[apksim] {msg}')
        return 0
    finally:
        _lifecycle_lock.release()


@contextmanager
def keep_apksim_minimized(
    delay: Optional[float] = None,
    interval: float = 1.0,
    package: Optional[str] = None,
    enabled: Callable[[], bool] = lambda: True,
):
    stop = threading.Event()

    def watch():
        while not stop.wait(interval):
            try:
                if enabled():
                    minimize_apksim_window(package=package, delay=delay)
            except Exception as error:
                logger.warning(f'[apksim] Window minimizer error: {error}')

    thread = threading.Thread(target=watch, name='ApksimMinimizer', daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)
