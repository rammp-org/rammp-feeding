"""glibc malloc tuning for a process that draws frames: keep freed memory instead of handing it back
to the kernel, so each frame's numpy / cv2 temporaries are not page-faulted in again.

Why: glibc serves an allocation over its mmap threshold (128 kB to start) with a fresh mmap and
unmaps it on free; it raises the threshold when such a block is freed, but trims the heap's top
whenever more than twice that is free. A frame's temporaries (a 720 x 450 float32 plane is 1.3
MB) come and go every frame, so in a process that only draws (the render worker) each frame
faults thousands of 4 kB pages back in: on abra, the scan sparkles frame took 13 ms with ~2100
page faults, and 8.5 ms with none after this tuning (docs/performance.md, "Allocation").

    from ramms_ui_tools.malloc import tune_malloc
    tune_malloc()          # once, early: the render worker and the feed process call it themselves

or, for a whole container (before the process starts, so it also covers rclpy and friends):

    ENV MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=268435456 MALLOC_TOP_PAD_=67108864

Linux with glibc only; anywhere else (macOS, musl) tune_malloc() does nothing and returns False.
Set RAMMS_UI_TUNE_MALLOC=0 to turn it off (to measure without it).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import platform

# mallopt() parameters (malloc.h)
M_TRIM_THRESHOLD = -1
M_TOP_PAD = -2
M_MMAP_THRESHOLD = -3

MMAP_THRESHOLD = 32 << 20  # glibc's ceiling on 64-bit (HEAP_MAX_SIZE / 2): bigger is refused
TRIM_THRESHOLD = 256 << 20  # keep up to this much free memory at the heap's top
TOP_PAD = 64 << 20  # grow the heap in steps this big (address space; pages cost when touched)

ENV_LINES = (
    f"MALLOC_MMAP_THRESHOLD_={MMAP_THRESHOLD} MALLOC_TRIM_THRESHOLD_={TRIM_THRESHOLD} "
    f"MALLOC_TOP_PAD_={TOP_PAD}"
)

_done: bool | None = None


def _libc():
    if platform.system() != "Linux":
        return None
    libc_ver = platform.libc_ver()[0]
    if libc_ver and libc_ver != "glibc":
        return None
    try:
        lib = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
    except OSError:
        return None
    return lib if hasattr(lib, "mallopt") else None


def tune_malloc(
    mmap_threshold: int = MMAP_THRESHOLD,
    trim_threshold: int = TRIM_THRESHOLD,
    top_pad: int = TOP_PAD,
) -> bool:
    """Set glibc's mmap threshold, trim threshold and top pad for this process (mallopt). True when
    all three were accepted; False off glibc, when RAMMS_UI_TUNE_MALLOC=0, or when glibc refused
    one. Safe to call more than once (the first call's result is kept)."""
    global _done
    if _done is not None:
        return _done
    if os.environ.get("RAMMS_UI_TUNE_MALLOC", "1").strip() in ("0", "false", "no", "off"):
        _done = False
        return False
    lib = _libc()
    if lib is None:
        _done = False
        return False
    lib.mallopt.argtypes = (ctypes.c_int, ctypes.c_int)
    lib.mallopt.restype = ctypes.c_int
    ok = True
    for param, value in (
        (M_MMAP_THRESHOLD, mmap_threshold),
        (M_TRIM_THRESHOLD, trim_threshold),
        (M_TOP_PAD, top_pad),
    ):
        ok &= lib.mallopt(param, int(value)) == 1
    _done = bool(ok)
    return _done
