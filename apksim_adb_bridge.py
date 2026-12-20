#!/usr/bin/env python3
"""
Enhanced ADB bridge for Google apksim (droidsim).

Proxies standard ADB TCP connections (default 127.0.0.1:5555) to `apksim adbd`
while adding/fixing commands that droidsim adbd lacks or hardcodes:
  - `screencap -p` / `exec-out screencap -p` / `screencap -p <path>` (real GPU compositor PNG)
  - `wm size` / `wm density` (live display size & density from control.sock)
  - `getprop ro.sf.lcd_density` / `ro.droidsim.display.size` (live display metrics)
  - `input [touchscreen|keyboard|...] tap|swipe|keyevent|text|motionevent`
  - `dumpsys display` (live display info)
All other ADB commands (`am`, `pm`, `dumpsys`, `logcat`, `settings`, `sync`/push/pull,
`install`, `getprop`, `abb_exec`, etc.) pass through transparently to `apksim adbd`.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib

A_SYNC = 0x434E5953
A_CNXN = 0x4E584E43
A_OPEN = 0x4E45504F
A_OKAY = 0x59414B4F
A_CLSE = 0x45534C43
A_WRTE = 0x45545257

SHELL_V2_STDOUT = 1
SHELL_V2_STDERR = 2
SHELL_V2_EXIT = 3

INPUT_SOURCES = {
    "dpad",
    "keyboard",
    "mouse",
    "touchpad",
    "gamepad",
    "touchnavigation",
    "joystick",
    "touchscreen",
    "stylus",
    "trackball",
}


def adb_checksum(data: bytes) -> int:
    return sum(data) & 0xFFFFFFFF


def pack_msg(cmd: int, arg0: int, arg1: int, data: bytes = b"") -> bytes:
    return struct.pack(
        "<6I",
        cmd,
        arg0,
        arg1,
        len(data),
        adb_checksum(data),
        cmd ^ 0xFFFFFFFF,
    ) + data


def recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def read_msg(sock: socket.socket) -> tuple[int, int, int, bytes] | None:
    hdr = recv_exact(sock, 24)
    if hdr is None:
        return None
    cmd, arg0, arg1, length, _crc, magic = struct.unpack("<6I", hdr)
    if (cmd ^ 0xFFFFFFFF) != magic:
        raise ValueError(f"Invalid ADB packet magic: cmd={cmd:#x} magic={magic:#x}")
    data = recv_exact(sock, length) if length else b""
    if data is None:
        return None
    return cmd, arg0, arg1, data


class ControlClient:
    def __init__(self, instance: str):
        self.instance = instance
        self.instance_dir = os.path.expanduser(f"~/.apksim/run/{instance}")
        self.sock_path = os.path.join(self.instance_dir, "control.sock")
        self.fastcap_sock_path = os.path.join(self.instance_dir, "fastcap.sock")

    def fastcap(self, mode: str = "PNG0", timeout: float = 2.0) -> bytes | None:
        """Read zero-copy IOSurface frame directly from apksim_sdl2_shim (~1.5 ms CPU vs 589 ms)."""
        if not os.path.exists(self.fastcap_sock_path):
            return None
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect(self.fastcap_sock_path)
            s.sendall((mode + "\n").encode("ascii"))
            hdr = recv_exact(s, 4)
            if not hdr:
                return None
            length = struct.unpack("<I", hdr)[0]
            if length < 16 or length > 64 * 1024 * 1024:
                return None
            return recv_exact(s, length)
        except OSError:
            return None
        finally:
            s.close()

    def request(self, cmd: str, timeout: float = 10.0) -> tuple[bool, bytes]:
        if not os.path.exists(self.sock_path):
            return False, f"apksim instance '{self.instance}' is not running\n".encode()
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect(self.sock_path)
            s.sendall((cmd + "\n").encode("utf-8"))
            buf = bytearray()
            while b"\n" not in buf:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
            if b"\n" not in buf:
                return False, b"empty response from control.sock\n"
            nl = buf.index(b"\n")
            hdr = buf[:nl].decode("utf-8", errors="replace").strip()
            body = bytearray(buf[nl + 1 :])
            parts = hdr.split()
            ok = len(parts) > 0 and parts[0] == "OK"
            if len(parts) >= 2 and parts[1].isdigit():
                need = int(parts[1])
                while len(body) < need:
                    chunk = s.recv(min(65536, need - len(body)))
                    if not chunk:
                        break
                    body.extend(chunk)
            elif not ok:
                rest = hdr[4:] if hdr.startswith("ERR ") else hdr
                if rest and not body:
                    body.extend((rest + "\n").encode("utf-8"))
            return ok, bytes(body)
        except OSError as e:
            return False, f"control.sock error: {e}\n".encode()
        finally:
            s.close()

    def display_info(self) -> dict | None:
        ok, body = self.request("display")
        if not ok:
            return None
        try:
            return json.loads(body.decode("utf-8"))
        except Exception:
            return None

    def map_android_path(self, path: str) -> str | None:
        p = os.path.normpath(path)
        for prefix, subdir in [
            ("/sdcard/", "sdcard"),
            ("/storage/emulated/0/", "sdcard"),
            ("/mnt/sdcard/", "sdcard"),
            ("/data/", "data"),
        ]:
            if p == prefix.rstrip("/"):
                return os.path.join(self.instance_dir, subdir)
            if p.startswith(prefix):
                rel = p[len(prefix) :]
                if ".." in rel.split("/"):
                    return None
                return os.path.join(self.instance_dir, subdir, rel)
        return None


def decode_png_rgba(png_data: bytes) -> tuple[int, int, bytes]:
    """Decode an 8-bit non-interlaced RGB/RGBA PNG into raw RGBA bytes."""
    if not png_data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Not a PNG")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos + 8 <= len(png_data):
        length, ctype = struct.unpack(">I4s", png_data[pos : pos + 8])
        chunk = png_data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _c, _f, interlace = struct.unpack(">IIBBBBB", chunk)
            if bit_depth != 8 or interlace != 0 or color_type not in (2, 6):
                raise ValueError(f"Unsupported PNG format: depth={bit_depth} type={color_type} interlace={interlace}")
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    bpp = 4 if color_type == 6 else 3
    stride = width * bpp
    raw = zlib.decompress(bytes(idat))
    prev = bytearray(stride)
    out = bytearray(width * height * 4)
    src = 0
    dst = 0
    for _y in range(height):
        flt = raw[src]
        src += 1
        row = bytearray(raw[src : src + stride])
        src += stride
        if flt == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        elif flt != 0:
            raise ValueError(f"Unsupported PNG filter {flt}")
        prev = row
        if bpp == 4:
            out[dst : dst + stride] = row
            dst += stride
        else:
            for i in range(0, stride, 3):
                out[dst] = row[i]
                out[dst + 1] = row[i + 1]
                out[dst + 2] = row[i + 2]
                out[dst + 3] = 255
                dst += 4
    return width, height, bytes(out)


def parse_shell_dest(dest: str) -> tuple[str | None, str]:
    if dest.startswith("exec:"):
        return "exec", dest[5:].strip()
    if dest.startswith("shell,v2"):
        colon = dest.find(":")
        if colon != -1:
            return "shell_v2", dest[colon + 1 :].strip()
    if dest.startswith("shell:"):
        return "shell_v1", dest[6:].strip()
    return None, ""


def handle_local_command(ctl: ControlClient, cmd_str: str) -> tuple[bytes, bytes, int] | None:
    """Return (stdout, stderr, exit_code) if handled locally, or None to proxy to apksim adbd."""
    if not cmd_str:
        return None
    # Do not intercept compound shell commands unless simple
    if any(op in cmd_str for op in ("|", "&&", "||", ";", ">", "<")):
        return None
    try:
        tokens = shlex.split(cmd_str)
    except ValueError:
        return None
    if not tokens:
        return None

    prog = os.path.basename(tokens[0])
    args = tokens[1:]

    # 1. screencap
    if prog == "screencap":
        png_mode = False
        out_path = None
        i = 0
        while i < len(args):
            a = args[i]
            if a == "-p":
                png_mode = True
            elif a == "-d":
                i += 1  # ignore display id
            elif not a.startswith("-"):
                out_path = a
                if out_path.lower().endswith(".png"):
                    png_mode = True
            i += 1
        payload = None
        if os.environ.get("APKSIM_FASTCAP", "1") != "0":
            payload = ctl.fastcap("PNG0" if png_mode else "RGBA", timeout=2.0)
        if payload is None:
            ok, png_bytes = ctl.request("screenshot", timeout=15.0)
            if not ok:
                return b"", png_bytes, 1
            payload = png_bytes
            if not png_mode:
                try:
                    w, h, rgba = decode_png_rgba(png_bytes)
                    payload = struct.pack("<4I", w, h, 1, 0) + rgba
                except Exception as e:
                    return b"", f"screencap raw decode error: {e}\n".encode(), 1
        if out_path:
            host_path = ctl.map_android_path(out_path)
            if not host_path:
                return b"", f"screencap: unsupported output path '{out_path}'\n".encode(), 1
            os.makedirs(os.path.dirname(host_path), exist_ok=True)
            with open(host_path, "wb") as f:
                f.write(payload)
            return b"", b"", 0
        return payload, b"", 0

    # 2. wm size / wm density
    if prog == "wm" and args:
        sub = args[0]
        info = ctl.display_info()
        if sub == "size":
            if len(args) == 1:
                if not info:
                    return b"", b"wm: instance not running\n", 1
                return f"Physical size: {info['width']}x{info['height']}\n".encode(), b"", 0
            if len(args) == 2 and "x" in args[1]:
                w, h = args[1].split("x", 1)
                if w.isdigit() and h.isdigit():
                    ok, body = ctl.request(f"resize {w} {h}")
                    return (b"", b"", 0) if ok else (b"", body, 1)
        if sub == "density" and len(args) == 1:
            if not info:
                return b"", b"wm: instance not running\n", 1
            return f"Physical density: {info['densityDpi']}\n".encode(), b"", 0

    # 3. getprop live display metrics
    if prog == "getprop" and len(args) == 1:
        key = args[0]
        if key in ("ro.sf.lcd_density", "ro.droidsim.display.size"):
            info = ctl.display_info()
            if info:
                if key == "ro.sf.lcd_density":
                    return f"{info['densityDpi']}\n".encode(), b"", 0
                return f"{info['width']}x{info['height']}\n".encode(), b"", 0

    # 4. input (tap / swipe / keyevent / text / motionevent)
    if prog == "input" and args:
        rest = list(args)
        if rest and rest[0].lower() in INPUT_SOURCES:
            rest.pop(0)
        if not rest:
            return b"", b"input: missing command\n", 1
        sub = rest[0].lower()
        sub_args = rest[1:]
        ctl_cmd = None
        if sub == "tap" and len(sub_args) >= 2:
            ctl_cmd = f"input tap {sub_args[0]} {sub_args[1]}"
        elif sub in ("swipe", "draganddrop") and len(sub_args) >= 4:
            ms = sub_args[4] if len(sub_args) >= 5 else "300"
            ctl_cmd = f"input swipe {sub_args[0]} {sub_args[1]} {sub_args[2]} {sub_args[3]} {ms}"
        elif sub == "keyevent" and sub_args:
            keys = [k for k in sub_args if not k.startswith("-")]
            norm = [k[8:] if k.startswith("KEYCODE_") else k for k in keys]
            if norm:
                ctl_cmd = "input key " + " ".join(norm)
        elif sub == "text" and sub_args:
            text = " ".join(sub_args).replace("%s", " ")
            ctl_cmd = "input text " + json.dumps(text)
        elif sub == "motionevent" and len(sub_args) >= 3:
            phase = sub_args[0].lower()
            if phase in ("down", "move", "up", "cancel"):
                ctl_cmd = f"input {phase} {sub_args[1]} {sub_args[2]}"
        if ctl_cmd:
            ok, body = ctl.request(ctl_cmd)
            return (b"", b"", 0) if ok else (b"", body, 1)

    # 5. dumpsys display / window / activity top
    if prog == "dumpsys" and args:
        sub = args[0]
        if sub == "display":
            info = ctl.display_info()
            if info:
                w, h, dpi = info["width"], info["height"], info["densityDpi"]
                rot = info.get("rotation", 0)
                out = (
                    "DISPLAY MANAGER (dumpsys display)\n"
                    f"  mBaseDisplayInfo=DisplayInfo{{\"Built-in Screen\", uniqueId \"local:0\", "
                    f"app {w} x {h}, real {w} x {h}, largest app {w} x {h}, smallest app {w} x {h}, "
                    f"60.0 fps, rotation {rot}, density {dpi} ({dpi}.0 x {dpi}.0) dpi}}\n"
                    f"  DisplayViewport{{type=INTERNAL, valid=true, isActive=true, displayId=0, "
                    f"uniqueId='local:0', orientation={rot}, logicalFrame=Rect(0, 0 - {w}, {h}), "
                    f"physicalFrame=Rect(0, 0 - {w}, {h}), deviceWidth={w}, deviceHeight={h}}}\n"
                )
                return out.encode(), b"", 0
        if sub == "window" and (len(args) == 1 or args[1] in ("windows", "displays")):
            info = ctl.display_info()
            if info:
                w, h, dpi = info["width"], info["height"], info["densityDpi"]
                rot = info.get("rotation", 0)
                act = f"{ctl.instance}/com.manjuu.azurlane.MainActivity"
                out = (
                    "WINDOW MANAGER DISPLAY CONTENTS (dumpsys window displays)\n"
                    f"  Display: mDisplayId=0 rootTasks=1\n"
                    f"    cur={w}x{h} {dpi}dpi rotation={rot} refreshRate=60.0\n\n"
                    "WINDOW MANAGER WINDOWS (dumpsys window windows)\n"
                    f"  Window #0 Window{{2 u0 {act}}}:\n"
                    f"    mActivityRecord=ActivityRecord{{7e8caa7 u0 {act} t1 RESUMED}}\n"
                    f"  mCurrentFocus=Window{{2 u0 {act}}}\n"
                    f"  mFocusedApp=ActivityRecord{{7e8caa7 u0 {act} t1}}\n"
                )
                return out.encode(), b"", 0
        if sub == "activity" and len(args) >= 2 and args[1] == "top":
            info = ctl.display_info()
            if info:
                act = f"{ctl.instance}/com.manjuu.azurlane.MainActivity"
                out = f"TASK {ctl.instance} id=1\n  ACTIVITY {act} 7e8caa7 pid=1000\n"
                return out.encode(), b"", 0

    return None


class LocalStream:
    def __init__(self, local_id: int, remote_id: int):
        self.local_id = local_id
        self.remote_id = remote_id
        self.okay_event = threading.Event()
        self.closed = False


class AdbSession:
    def __init__(self, host_sock: socket.socket, upstream_port: int, ctl: ControlClient, verbose: bool):
        self.host_sock = host_sock
        self.upstream_port = upstream_port
        self.ctl = ctl
        self.verbose = verbose
        self.host_lock = threading.Lock()
        self.up_lock = threading.Lock()
        self.local_lock = threading.Lock()
        self.local_streams: dict[int, LocalStream] = {}
        self.next_local_id = 0x40000001
        self.maxdata = 65536
        self.stop_event = threading.Event()
        self.up_sock: socket.socket | None = None

    def send_host(self, cmd: int, arg0: int, arg1: int, data: bytes = b"") -> None:
        pkt = pack_msg(cmd, arg0, arg1, data)
        with self.host_lock:
            self.host_sock.sendall(pkt)

    def send_up(self, cmd: int, arg0: int, arg1: int, data: bytes = b"") -> None:
        assert self.up_sock is not None
        pkt = pack_msg(cmd, arg0, arg1, data)
        with self.up_lock:
            self.up_sock.sendall(pkt)

    def run_local_stream(self, stream: LocalStream, mode: str, cmd_str: str) -> None:
        try:
            self.send_host(A_OKAY, stream.local_id, stream.remote_id)
            res = handle_local_command(self.ctl, cmd_str)
            if res is None:
                stdout, stderr, code = b"", b"internal dispatch error\n", 1
            else:
                stdout, stderr, code = res

            chunk_lim = max(4096, min(self.maxdata - 16, 262144))

            def write_chunk(payload: bytes) -> bool:
                if stream.closed or self.stop_event.is_set():
                    return False
                stream.okay_event.clear()
                self.send_host(A_WRTE, stream.local_id, stream.remote_id, payload)
                return stream.okay_event.wait(timeout=15.0) and not stream.closed

            if mode == "shell_v2":
                for sid, buf in ((SHELL_V2_STDOUT, stdout), (SHELL_V2_STDERR, stderr)):
                    for off in range(0, len(buf), chunk_lim):
                        part = buf[off : off + chunk_lim]
                        frame = struct.pack("<BI", sid, len(part)) + part
                        if not write_chunk(frame):
                            return
                exit_frame = struct.pack("<BIB", SHELL_V2_EXIT, 1, code & 0xFF)
                write_chunk(exit_frame)
            else:
                combined = stdout + stderr
                for off in range(0, len(combined), chunk_lim):
                    if not write_chunk(combined[off : off + chunk_lim]):
                        return
        except OSError:
            pass
        finally:
            with self.local_lock:
                self.local_streams.pop(stream.local_id, None)
            try:
                self.send_host(A_CLSE, stream.local_id, stream.remote_id)
            except OSError:
                pass

    def pump_upstream(self) -> None:
        assert self.up_sock is not None
        try:
            while not self.stop_event.is_set():
                msg = read_msg(self.up_sock)
                if msg is None:
                    break
                cmd, arg0, arg1, data = msg
                if cmd == A_CNXN and arg1 > 0:
                    self.maxdata = min(self.maxdata, arg1)
                self.send_host(cmd, arg0, arg1, data)
        except OSError:
            pass
        finally:
            self.stop_event.set()
            try:
                self.host_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def serve(self) -> None:
        try:
            self.up_sock = socket.create_connection(("127.0.0.1", self.upstream_port), timeout=5.0)
            self.up_sock.settimeout(None)
        except OSError as e:
            if self.verbose:
                print(f"[adb-bridge] upstream connect failed: {e}", file=sys.stderr, flush=True)
            self.host_sock.close()
            return

        t_up = threading.Thread(target=self.pump_upstream, daemon=True)
        t_up.start()

        try:
            while not self.stop_event.is_set():
                msg = read_msg(self.host_sock)
                if msg is None:
                    break
                cmd, arg0, arg1, data = msg

                if cmd == A_CNXN:
                    if arg1 > 0:
                        self.maxdata = min(arg1, 262144)
                    self.send_up(cmd, arg0, arg1, data)
                    continue

                if cmd == A_OPEN:
                    dest = data.rstrip(b"\x00").decode("utf-8", errors="replace")
                    mode, shell_cmd = parse_shell_dest(dest)
                    # Dry-check whether this command should be handled locally
                    if mode and self._should_intercept(shell_cmd):
                        with self.local_lock:
                            lid = self.next_local_id
                            self.next_local_id += 1
                            st = LocalStream(lid, arg0)
                            self.local_streams[lid] = st
                        if self.verbose:
                            print(f"[adb-bridge] LOCAL {mode}: {shell_cmd}", file=sys.stderr, flush=True)
                        threading.Thread(
                            target=self.run_local_stream,
                            args=(st, mode, shell_cmd),
                            daemon=True,
                        ).start()
                        continue
                    self.send_up(cmd, arg0, arg1, data)
                    continue

                # Check if packet targets one of our local streams (arg1 == local_id)
                with self.local_lock:
                    st = self.local_streams.get(arg1)
                if st is not None:
                    if cmd == A_OKAY:
                        st.okay_event.set()
                    elif cmd == A_CLSE:
                        st.closed = True
                        st.okay_event.set()
                        with self.local_lock:
                            self.local_streams.pop(arg1, None)
                    elif cmd == A_WRTE:
                        self.send_host(A_OKAY, st.local_id, st.remote_id)
                    continue

                self.send_up(cmd, arg0, arg1, data)
        except (OSError, ValueError):
            pass
        finally:
            self.stop_event.set()
            with self.local_lock:
                for st in self.local_streams.values():
                    st.closed = True
                    st.okay_event.set()
                self.local_streams.clear()
            for s in (self.host_sock, self.up_sock):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    @staticmethod
    def _should_intercept(cmd_str: str) -> bool:
        if not cmd_str or any(op in cmd_str for op in ("|", "&&", "||", ";", ">", "<")):
            return False
        try:
            tokens = shlex.split(cmd_str)
        except ValueError:
            return False
        if not tokens:
            return False
        prog = os.path.basename(tokens[0])
        args = tokens[1:]
        if prog == "screencap":
            return True
        if prog == "wm" and args and args[0] in ("size", "density"):
            return True
        if prog == "getprop" and len(args) == 1 and args[0] in ("ro.sf.lcd_density", "ro.droidsim.display.size"):
            return True
        if prog == "input" and args:
            return True
        if prog == "dumpsys" and args:
            if args[0] == "display":
                return True
            if args[0] == "window" and (len(args) == 1 or args[1] in ("windows", "displays")):
                return True
            if args[0] == "activity" and len(args) >= 2 and args[1] == "top":
                return True
        return False


def start_upstream_adbd(instance: str, port: int, verbose: bool) -> subprocess.Popen:
    env = os.environ.copy()
    env["ANDROID_CLI_APKSIM"] = "1"
    env["PATH"] = (
        os.path.expanduser("~/.local/bin")
        + ":"
        + os.path.expanduser("~/Library/Android/sdk/platform-tools")
        + ":/opt/homebrew/bin:/usr/local/bin:"
        + env.get("PATH", "")
    )
    cmd = [
        "android",
        "--no-metrics",
        "apksim",
        "--",
        "adbd",
        "--instance",
        instance,
        "--port",
        str(port),
        "--no-register",
    ]
    if verbose:
        cmd.append("-v")
    return subprocess.Popen(
        cmd,
        env=env,
        stdout=sys.stderr if verbose else subprocess.DEVNULL,
        stderr=sys.stderr if verbose else subprocess.DEVNULL,
    )


def wait_for_port(port: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Enhanced ADB bridge for Google apksim")
    parser.add_argument("--instance", default="com.tencent.tmgp.bilibili.blhx")
    parser.add_argument("--port", type=int, default=5555, help="Public ADB TCP port (default: 5555)")
    parser.add_argument("--upstream-port", type=int, default=0, help="Internal apksim adbd port (default: port+2)")
    parser.add_argument("--no-connect", action="store_true", help="Do not run `adb connect 127.0.0.1:<port>`")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    up_port = args.upstream_port or (args.port + 2)
    ctl = ControlClient(args.instance)

    up_proc = start_upstream_adbd(args.instance, up_port, args.verbose)
    if not wait_for_port(up_port, timeout=6.0):
        print(f"[adb-bridge] failed to start upstream apksim adbd on 127.0.0.1:{up_port}", file=sys.stderr)
        up_proc.terminate()
        return 1

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(16)
    srv.settimeout(0.5)

    stopping = False

    def handle_sig(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    print(
        f"[adb-bridge] listening on 127.0.0.1:{args.port} (instance={args.instance}, upstream={up_port})",
        flush=True,
    )

    if not args.no_connect:
        def _auto_connect():
            time.sleep(0.15)
            adb_bin = os.path.expanduser("~/.local/bin/adb")
            if not os.path.exists(adb_bin):
                adb_bin = "adb"
            try:
                subprocess.run(
                    [adb_bin, "connect", f"127.0.0.1:{args.port}"],
                    stdout=sys.stderr if args.verbose else subprocess.DEVNULL,
                    stderr=sys.stderr if args.verbose else subprocess.DEVNULL,
                    timeout=5,
                )
            except Exception:
                pass

        threading.Thread(target=_auto_connect, daemon=True).start()

    try:
        while not stopping:
            if up_proc.poll() is not None:
                if args.verbose:
                    print("[adb-bridge] upstream apksim adbd exited; restarting", file=sys.stderr, flush=True)
                up_proc = start_upstream_adbd(args.instance, up_port, args.verbose)
                wait_for_port(up_port, timeout=3.0)
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            session = AdbSession(conn, up_port, ctl, args.verbose)
            threading.Thread(target=session.serve, daemon=True).start()
    finally:
        srv.close()
        if not args.no_connect:
            adb_bin = os.path.expanduser("~/.local/bin/adb")
            if not os.path.exists(adb_bin):
                adb_bin = "adb"
            try:
                subprocess.run(
                    [adb_bin, "disconnect", f"127.0.0.1:{args.port}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                )
            except Exception:
                pass
        if up_proc.poll() is None:
            up_proc.terminate()
            try:
                up_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                up_proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
