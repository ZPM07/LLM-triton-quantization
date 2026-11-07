"""Замер latency BF16 GEMM (Y = X @ W.T) на CUDA events."""

import numpy as np
import torch

# Колонки CSV бенчмарка зафиксированы техническим контрактом проекта.
BENCHMARK_CSV_COLUMNS = (
    "timestamp",
    "git_commit",
    "gpu_name",
    "torch_version",
    "triton_version",
    "dtype",
    "method",
    "layer_name",
    "M",
    "N",
    "K",
    "group_size",
    "packing",
    "warmup_iters",
    "measurement_iters",
    "median_ms",
    "mean_ms",
    "std_ms",
    "p95_ms",
    "tokens_per_second",
    "speedup",
    "weight_bytes",
    "scale_bytes",
    "total_quant_bytes",
)

DEFAULT_WARMUP_ITERS = 25
DEFAULT_MEASUREMENT_ITERS = 100


def benchmark_gemm_bf16(m: int, n: int, k: int,
                        warmup_iters: int = DEFAULT_WARMUP_ITERS,
                        measurement_iters: int = DEFAULT_MEASUREMENT_ITERS,
                        device: str = "cuda") -> dict:
    """Меряет latency X @ W.T для X [M,K], W [N,K] в BF16, по одной итерации на замер.

    Возвращает median_ms, mean_ms, std_ms, p95_ms (мс), times_ms — сырые времена
    всех измерительных итераций, weight_bytes — размер весов слоя в BF16.
    """
    generator = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device, generator=generator)
    weight = torch.randn(n, k, dtype=torch.bfloat16, device=device, generator=generator)

    for _ in range(warmup_iters):
        x @ weight.t()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(measurement_iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(measurement_iters)]
    for start, end in zip(starts, ends):
        start.record()
        x @ weight.t()
        end.record()
    torch.cuda.synchronize()

    times_ms = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)])
    return {
        "median_ms": float(np.median(times_ms)),
        "mean_ms": float(times_ms.mean()),
        "std_ms": float(times_ms.std(ddof=1)) if measurement_iters > 1 else 0.0,
        "p95_ms": float(np.percentile(times_ms, 95)),
        "times_ms": [float(t) for t in times_ms],
        "weight_bytes": n * k * weight.element_size(),
    }
