"""Deterministic JSON output, checksums and the environment record."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from fractions import Fraction
from pathlib import Path


def _enc(obj):
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _enc(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_enc(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_enc(v) for v in obj)
    if hasattr(obj, "tolist"):                       # numpy scalars and arrays
        return _enc(obj.tolist())
    return obj


def dump_json(obj, path, compact=False):
    """Write sorted JSON with a trailing newline (byte-stable for exact content); indented unless
    compact=True (large data files)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(_enc(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    else:
        text = json.dumps(_enc(obj), sort_keys=True, indent=1, ensure_ascii=False) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(root, patterns, out_name="SHA256SUMS"):
    """SHA-256 of every file matching the glob patterns under root, sorted by path."""
    root = Path(root)
    files = sorted({p for pat in patterns for p in root.glob(pat) if p.is_file()})
    lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in files]
    out = root / out_name
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return out, len(lines)


def verify_checksums(root, sums_name="SHA256SUMS"):
    root = Path(root)
    bad, total = [], 0
    with open(root / sums_name, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            digest, rel = line.split("  ", 1)
            total += 1
            p = root / rel
            if not p.exists() or sha256_file(p) != digest:
                bad.append(rel)
    return total, bad


def cpu_name():
    """Marketing name of the CPU (Windows registry, /proc/cpuinfo or sysctl); None if unknown."""
    try:
        if sys.platform.startswith("win"):
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            import subprocess
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
            return out.stdout.strip() or None
    except Exception:                                # pragma: no cover
        return None
    return None


def environment_record():
    import numpy
    import scipy
    import matplotlib
    rec = {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_name": cpu_name(),
        "cpu_count": os.cpu_count(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "lp_solver": "scipy.optimize.linprog(method='highs'), default options, presolve on, "
                     "thread count not set",
    }
    try:
        import pytest
        rec["pytest"] = pytest.__version__
    except ImportError:                              # pragma: no cover
        rec["pytest"] = None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):      # Windows only
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        if hasattr(ctypes, "windll"):
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            rec["ram_gb"] = round(st.ullTotalPhys / 2**30, 1)
        elif hasattr(os, "sysconf"):
            rec["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:                                # pragma: no cover
        rec["ram_gb"] = None
    return rec
