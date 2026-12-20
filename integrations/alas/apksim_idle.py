"""
Optional adaptive idle FPS controller for Google apksim on macOS.

When ALAS enters `wait_until` (e.g. `Stay there during wait`) while apksim stays
running, this helper sends `IDLE <fps>` over apksim's local `fastcap.sock` to drop
rendering to ultra-low FPS (default 5 FPS) and sends `ACTIVE` immediately before
the next task resumes. If `fastcap.sock` is absent (e.g. MuMu / BlueStacks), every
operation is a fast, silent no-op.
"""
from contextlib import contextmanager
import os
import socket

from module.logger import logger


def _resolve_sock_path(package_name=None):
    env_sock = os.environ.get('APKSIM_FASTCAP_SOCK', '').strip()
    if env_sock:
        return env_sock
    pkg = (package_name or '').strip() or os.environ.get('APKSIM_PKG', '').strip()
    if not pkg or pkg == 'auto':
        pkg = 'com.tencent.tmgp.bilibili.blhx'
    return os.path.expanduser(f'~/.apksim/run/{pkg}/fastcap.sock')


def _parse_idle_fps(idle_fps=None):
    if idle_fps is not None:
        return max(0, int(idle_fps))
    raw = os.environ.get('APKSIM_IDLE_FPS', '5').strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 5


def send_apksim_cmd(cmd, package_name=None, timeout=0.5):
    sock_path = _resolve_sock_path(package_name)
    if not sock_path or not os.path.exists(sock_path):
        return None
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(sock_path)
        s.sendall((cmd.rstrip('\n') + '\n').encode('ascii'))
        data = s.recv(128)
        return data.decode('ascii', errors='replace').strip()
    except OSError:
        return None
    finally:
        try:
            s.close()
        except OSError:
            pass


@contextmanager
def apksim_idle_fps(package_name=None, idle_fps=None, enabled=True):
    if not enabled:
        yield
        return
    fps = _parse_idle_fps(idle_fps)
    if fps <= 0:
        yield
        return
    resp = send_apksim_cmd(f'IDLE {fps}', package_name=package_name)
    active = resp is not None and resp.startswith('OK')
    if active:
        logger.info(f'[apksim] Idle wait -> FPS throttled ({resp})')
    try:
        yield
    finally:
        if active:
            restored = send_apksim_cmd('ACTIVE', package_name=package_name)
            if restored:
                logger.info(f'[apksim] Idle wait ended -> FPS restored ({restored})')
