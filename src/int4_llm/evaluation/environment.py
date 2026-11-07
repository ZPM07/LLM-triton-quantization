"""Снимок окружения experiment'а: версии, GPU, git commit, smoke-проверка Triton."""

import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SNAPSHOT_KEYS = (
    "timestamp",
    "git_commit",
    "python_version",
    "platform",
    "torch_version",
    "cuda_runtime",
    "cuda_driver",
    "triton_version",
    "transformers_version",
    "datasets_version",
    "numpy_version",
    "gpu_name",
    "gpu_memory_total",
    "triton_smoke",
)


def get_git_commit() -> str:
    """Короткий HEAD с суффиксом -dirty при изменённом рабочем дереве."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return f"{head}-dirty" if dirty else head
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def triton_smoke() -> str:
    """Компиляция и запуск тривиального Triton-кернела; статус строкой."""
    try:
        import torch
        import triton
        import triton.language as tl

        @triton.jit
        def _add_kernel(x_ptr, out_ptr, n: tl.constexpr, block: tl.constexpr):
            offs = tl.arange(0, block)
            x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
            tl.store(out_ptr + offs, x + 1.0, mask=offs < n)

        x = torch.arange(16, device="cuda", dtype=torch.float32)
        out = torch.empty_like(x)
        _add_kernel[(1,)](x, out, n=16, block=16)
        ok = torch.equal(out, x + 1.0)
        return "PASS" if ok else "FAIL (результат кернела не верен)"
    except Exception as exc:
        return f"FAIL ({type(exc).__name__}: {exc})"


def collect_environment_info(include_triton_smoke: bool = True) -> dict[str, str]:
    """Собирает версии Python/библиотек, GPU-сведения и результат Triton smoke."""
    import numpy
    import torch
    import triton

    try:
        nvidia_smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        first_gpu = nvidia_smi.splitlines()[0]
        gpu_name, cuda_driver, gpu_memory = (p.strip() for p in first_gpu.split(","))
    except (OSError, subprocess.CalledProcessError, IndexError):
        gpu_name, cuda_driver, gpu_memory = "нет GPU", "нет GPU", "нет GPU"

    info = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda or "нет",
        "cuda_driver": cuda_driver,
        "triton_version": triton.__version__,
        "transformers_version": _package_version("transformers"),
        "datasets_version": _package_version("datasets"),
        "numpy_version": numpy.__version__,
        "gpu_name": gpu_name,
        "gpu_memory_total": gpu_memory,
        "triton_smoke": triton_smoke() if include_triton_smoke else "NOT RUN",
    }
    return {key: info[key] for key in SNAPSHOT_KEYS}


def _package_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return "не установлен"


def save_environment_snapshot(path: Path,
                              include_triton_smoke: bool = True) -> Path:
    """Пишет environment.txt (key: value построчно), возвращает путь."""
    info = collect_environment_info(include_triton_smoke=include_triton_smoke)
    lines = [f"{key}: {value}" for key, value in info.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
