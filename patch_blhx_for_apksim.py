#!/usr/bin/env python3
"""
Idempotent compatibility patcher for Azur Lane (com.tencent.tmgp.bilibili.blhx v9803)
running on Google Android CLI apksim (droidsim) on macOS Apple Silicon.

Fixes applied to the extracted arm64 libraries inside ~/.apksim/run/...:
  1. libmsaoaidsec.so / libmsaoaidauth.so: bypass NagaLinker /proc & linker64 scan crash.
  2. libil2cpp.so: switch Boehm GC SIG_SUSPEND from Linux SIGPWR(30) (collides with Darwin
     SIGUSR1=30 -> relayed as Linux 10) to SIGXFSZ(25), and shim unimplemented memalign@plt
     to posix_memalign@plt.
  3. libunity.so: load libGLESv3.so (which exports glGetStringi / GLES 3.0+ in apksim),
     shim unimplemented memalign@plt to posix_memalign@plt, and return valid CPU core count
     (8) and RAM (8192 MB / 4096 MB) where Linux /sys and /proc/meminfo are unavailable.
"""

from __future__ import annotations

import glob
import os
import stat
import struct
import sys


def enc_b(pc: int, target: int) -> int:
    return 0x14000000 | (((target - pc) >> 2) & 0x03FFFFFF)


def enc_bl(pc: int, target: int) -> int:
    return 0x94000000 | (((target - pc) >> 2) & 0x03FFFFFF)


def find_libdir() -> str:
    base = os.path.expanduser(
        "~/.apksim/run/com.tencent.tmgp.bilibili.blhx/data/app/com.tencent.tmgp.bilibili.blhx-*/lib/arm64"
    )
    matches = sorted(glob.glob(base))
    if not matches:
        raise FileNotFoundError(f"Installed apksim lib directory not found matching: {base}")
    return matches[-1]


def patch_bytes(
    path: str,
    edits: list[tuple[int, bytes | tuple[bytes, ...], bytes]],
    check_only: bool = False,
) -> str:
    """Apply (file_offset, expected_orig_or_tuple, replacement) edits idempotently."""
    with open(path, "rb") as f:
        data = bytearray(f.read())

    need_write = False
    for off, orig_spec, repl in edits:
        orig_variants = orig_spec if isinstance(orig_spec, tuple) else (orig_spec,)
        for v in orig_variants:
            assert len(v) == len(repl)
        cur = bytes(data[off : off + len(repl)])
        if cur == repl:
            continue
        if cur not in orig_variants:
            expected_hex = " | ".join(v.hex() for v in orig_variants)
            raise RuntimeError(
                f"{os.path.basename(path)}@{hex(off)}: unexpected bytes {cur.hex()} "
                f"(expected orig [{expected_hex}] or patched {repl.hex()})"
            )
        data[off : off + len(repl)] = repl
        need_write = True

    if not need_write:
        return "already patched"
    if check_only:
        return "needs patch"

    st = os.stat(path)
    os.chmod(path, st.st_mode | stat.S_IWUSR)
    with open(path, "wb") as f:
        f.write(data)
    os.chmod(path, st.st_mode)
    return "patched"


def build_memalign_edits(
    plt0: int,
    memalign_plt: int,
    posix_plt: int,
    delta: int,
    orig_memalign_hex: str,
    orig_plt0_hex: str,
):
    part1 = struct.pack(
        "<4I",
        0xA9BE7BFD,  # stp x29, x30, [sp, #-0x20]!
        0xF9000FFF,  # str xzr, [sp, #0x18]
        0xAA0103E2,  # mov x2, x1
        enc_b(memalign_plt + 12, plt0),
    )
    part2 = struct.pack(
        "<8I",
        0xF100201F,  # cmp x0, #8
        0xD2800108,  # mov x8, #8
        0x9A803101,  # csel x1, x8, x0, lo
        0x910063E0,  # add x0, sp, #0x18
        enc_bl(plt0 + 16, posix_plt),
        0xF9400FE0,  # ldr x0, [sp, #0x18]
        0xA8C27BFD,  # ldp x29, x30, [sp], #0x20
        0xD65F03C0,  # ret
    )
    return [
        (memalign_plt - delta, bytes.fromhex(orig_memalign_hex), part1),
        (plt0 - delta, bytes.fromhex(orig_plt0_hex), part2),
    ]


def enc_cpu_count(cores: int) -> bytes:
    assert 1 <= cores <= 16
    return struct.pack("<2I", 0x52800000 | (cores << 5), 0xD65F03C0)


def enc_detect_cpu_cores(cores: int) -> bytes:
    assert 1 <= cores <= 16
    mask = (1 << cores) - 1
    return struct.pack("<3I", 0xD2800000 | (cores << 5), 0xD2800001 | (mask << 5), 0xD65F03C0)


def main() -> int:
    check_only = "--check" in sys.argv
    cores = 2
    args = []
    it = iter(sys.argv[1:])
    for a in it:
        if a == "--check":
            continue
        if a == "--cores":
            cores = int(next(it))
            continue
        if a.startswith("--cores="):
            cores = int(a.split("=", 1)[1])
            continue
        args.append(a)
    libdir = args[0] if args else find_libdir()
    print(f"Target libdir: {libdir} (Unity CPU cores={cores})")

    # 1. libmsaoaidsec.so
    sec = os.path.join(libdir, "libmsaoaidsec.so")
    status = patch_bytes(
        sec,
        [
            (0x151B0, bytes.fromhex("fc6fbaa9"), struct.pack("<I", 0xD65F03C0)),
            (0x15628, bytes.fromhex("ff4301d1f75b02a9"), struct.pack("<II", 0x12800000, 0xD65F03C0)),
        ],
        check_only=check_only,
    )
    print(f"  libmsaoaidsec.so:  {status}")

    # 2. libmsaoaidauth.so
    auth = os.path.join(libdir, "libmsaoaidauth.so")
    status = patch_bytes(
        auth,
        [
            (0x14308, bytes.fromhex("ff0302d1"), struct.pack("<I", 0xD65F03C0)),
            (0x144F4, bytes.fromhex("ff4301d1f75b02a9"), struct.pack("<II", 0x12800000, 0xD65F03C0)),
        ],
        check_only=check_only,
    )
    print(f"  libmsaoaidauth.so: {status}")

    # 3. libil2cpp.so
    il2cpp = os.path.join(libdir, "libil2cpp.so")
    il2cpp_edits = [
        # GC_sig_suspend: mov w8, #30 (SIGPWR) -> mov w8, #25 (SIGXFSZ)
        (0x3448C18, struct.pack("<I", 0x528003C8), struct.pack("<I", 0x52800328)),
    ] + build_memalign_edits(
        0x6CC63E0,
        0x6CC7130,
        0x6CC8500,
        0x4000,
        "102900d0114641f910220a9120021fd6",
        "f07bbfa9102900d011f645f910a22f9120021fd61f2003d51f2003d51f2003d5",
    )
    status = patch_bytes(il2cpp, il2cpp_edits, check_only=check_only)
    print(f"  libil2cpp.so:      {status}")

    # 4. libunity.so
    unity = os.path.join(libdir, "libunity.so")
    cpu_orig_variants = (bytes.fromhex("f37bbfa9731600d0"),) + tuple(
        enc_cpu_count(n) for n in range(1, 17)
    )
    detect_orig_variants = (bytes.fromhex("e80f19fcfd7b01a9fc6f02a9"),) + tuple(
        enc_detect_cpu_cores(n) for n in range(1, 17)
    )
    unity_edits = [
        (0x1D2868, b"libGLESv2.so", b"libGLESv3.so"),
        # android_getCpuCount -> cores (default 2)
        (0x15EA930 - 0x4000, cpu_orig_variants, enc_cpu_count(cores)),
        # DetectCPUCores -> cores (default 2, mask 0x3)
        (0x9CF1E4 - 0x4000, detect_orig_variants, enc_detect_cpu_cores(cores)),
        # GetTotalMemoryMB -> 8192 MB
        (0x9EB94C - 0x4000, bytes.fromhex("fe0f1ff8d4700094"), struct.pack("<2I", 0x52840000, 0xD65F03C0)),
        # GetFreeMemoryMB -> 4096 MB
        (0x9EB964 - 0x4000, bytes.fromhex("fe0f1ff8ce700094"), struct.pack("<2I", 0x52820000, 0xD65F03C0)),
    ] + build_memalign_edits(
        0x1771070,
        0x1772B60,
        0x1772B70,
        0x4000,
        "d00300d0116e44f91062239120021fd6",
        "f07bbfa9d00300d011b645f910a22d9120021fd61f2003d51f2003d51f2003d5",
    )
    status = patch_bytes(unity, unity_edits, check_only=check_only)
    print(f"  libunity.so:       {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
