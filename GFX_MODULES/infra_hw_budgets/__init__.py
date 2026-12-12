"""infra_hw_budgets - size caches and worker pools to a fraction of the machine.

    workers  = max(2, cpu_count / 4)       cpu_count counts SMT threads -> half the physical cores
    ram      = fraction * free physical RAM at call time (Windows GlobalMemoryStatusEx)
    vram     = fraction * GPU memory (nvidia-smi), else a fallback
    dpi      = enable per-monitor DPI awareness -> native-resolution rendering; returns UI scale
Default fraction 0.5 = "half of the spare capacity".
"""
import ctypes
import os
import shutil
import subprocess

from gfx_core import Module, register

__all__ = ["decode_workers", "ram_budget_bytes", "vram_budget_bytes", "enable_dpi_awareness", "HardwareBudgets"]


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
               [(n, ctypes.c_ulonglong) for n in ("total_phys", "avail_phys", "total_page", "avail_page",
                                                  "total_virtual", "avail_virtual", "avail_ext_virtual")]


def decode_workers():
    return max(2, (os.cpu_count() or 4) // 4)


def ram_budget_bytes(fraction=0.5, fallback=4 << 30):
    if os.name == "nt":
        ms = _MemoryStatus()
        ms.dwLength = ctypes.sizeof(ms)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return int(ms.avail_phys * fraction)
    return fallback


def vram_budget_bytes(fraction=0.5, fallback=2 << 30):
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            return int(int(out.split()[0]) * (1 << 20) * fraction)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
    return fallback


def enable_dpi_awareness():
    """Call before creating windows. Returns the UI scale (1.25 at 125 % Windows scaling)."""
    if os.name != "nt":
        return 1.0
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            return 1.0
    try:
        return ctypes.windll.user32.GetDpiForSystem() / 96
    except (AttributeError, OSError):
        return 1.0


@register
class HardwareBudgets(Module):
    NAME = "infra_hw_budgets"
    KIND = "infra"

    def __init__(self, fraction=0.5, enabled=True):
        super().__init__(enabled=enabled)
        self.workers = decode_workers()
        self.ram_bytes = ram_budget_bytes(fraction)
        self.vram_bytes = vram_budget_bytes(fraction)

    def __repr__(self):
        return (f"HardwareBudgets(workers={self.workers}, ram={self.ram_bytes >> 20} MB, "
                f"vram={self.vram_bytes >> 20} MB)")
