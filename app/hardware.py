import os
import platform
import subprocess
import ctypes
import sys
import sysconfig
from functools import lru_cache
from pathlib import Path

import psutil


@lru_cache(maxsize=1)
def cuda_runtime():
    """Load optional, application-local cuBLAS libraries without changing the system PATH."""
    if os.name != "nt":
        return ()
    vendor = Path(sysconfig.get_path("purelib")) / "nvidia"
    dirs = [
        Path(sys.executable).parent / "accelerators" / "cuda12",
        vendor / "cuda_nvrtc" / "bin",
        vendor / "cublas" / "bin",
    ]
    handles = [os.add_dll_directory(str(folder)) for folder in dirs if folder.is_dir()]
    try:
        for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
            path = next((d / name for d in dirs if (d / name).is_file()), None)
            handles.append(ctypes.WinDLL(str(path or name)))
    except OSError:
        return ()
    return tuple(handles)


def hardware():
    cpu = platform.processor() or platform.machine()
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as k:
                cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = "CPU"
    return f"{cpu} · {psutil.cpu_count()} threads\nRAM {psutil.virtual_memory().total / 2**30:.1f} GiB\n{gpu}"
