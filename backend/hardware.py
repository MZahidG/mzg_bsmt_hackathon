import os
import json
from pathlib import Path
import platform
import shutil
import subprocess
from functools import lru_cache
from importlib.util import find_spec
import psutil
from .storage import ROOT


def command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


@lru_cache(maxsize=1)
def describe():
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    gpu = (
        command("system_profiler", "SPDisplaysDataType")
        if apple
        else command("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")
    )
    name = next(
        (l.split(":", 1)[1].strip() for l in gpu.splitlines() if "Chipset Model:" in l),
        gpu or "GPU algılanmadı",
    )
    torch_info = {"installed": False, "mps": False, "cuda": False}
    if find_spec("torch"):
        import torch

        torch_info = {
            "installed": True,
            "mps": torch.backends.mps.is_available(),
            "cuda": torch.cuda.is_available(),
        }
    chip = (
        command("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor() or platform.machine()
    )
    checked = Path(__file__).resolve().parents[1] / "benchmarks" / "apple_acceleration.json"
    diagnostics = (
        json.loads(checked.read_text()) if apple and checked.exists() and chip == "Apple M4 Pro" else {}
    )
    return dict(
        os=platform.platform(),
        cpu=chip,
        arch=platform.machine(),
        gpu=name,
        ram_gb=round(psutil.virtual_memory().total / 2**30, 1),
        vram="Birleşik bellek" if apple else gpu,
        apple_silicon=apple,
        torch=torch_info,
        host_diagnostic=diagnostics,
        mlx_installed=bool(find_spec("mlx")),
        python=platform.python_version(),
        node=command("node", "--version"),
        disk_free_gb=round(shutil.disk_usage(ROOT).free / 2**30, 1),
        backend="MediaPipe CPU / XNNPACK",
        cores=os.cpu_count(),
        engines=[
            dict(id=k, label=v, available=True)
            for k, v in [
                ("auto", "Otomatik"),
                ("fast", "Hızlı"),
                ("detail", "Detaylı"),
                ("hybrid", "Hibrit"),
            ]
        ],
        tools={k: bool(shutil.which(k)) for k in ("git", "ffmpeg", "cmake", "clang", "npm", "brew")},
    )
