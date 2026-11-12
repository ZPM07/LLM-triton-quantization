"""Примитивы benchmark-а этапа 4: замер latency, общий кейс, производные метрики.

Правила измерения по ТЗ §этап 4: прогрев до измерений, CUDA events на каждую
операцию с синхронизацией после каждого повтора, median/mean/std/p95 и сырые
времена каждого повтора. ``GemmCase`` гарантирует одинаковые входные активации
и одну исходную матрицу весов для BF16- и INT4-путей. Все CUDA-операции
исполняются на ТЕКУЩЕМ устройстве: вызывающий код с явным устройством обязан
сменить его через ``torch.cuda.set_device`` до замеров.
"""

import statistics
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from int4_llm.kernels.pack import pack_int8_triton
from int4_llm.quantization.reference import quantize_weight_reference

DEFAULT_WARMUP_ITERS = 25
DEFAULT_MEASUREMENT_ITERS = 100
# Канонический seed кейсов этапа 4; фиксируется в meta raw JSON.
CASE_SEED = 0

EXPERIMENT_GEMM_ONLY = "gemm_kernel_only"
EXPERIMENT_FULL_OP_BIAS = "full_op_bias"
EXPERIMENT_REFERENCE_PATH = "reference_path"
EXPERIMENT_WEIGHT_PREP = "weight_prep"

METHOD_BF16_GEMM = "bf16_gemm"
METHOD_INT4_FUSED = "int4_fused"
METHOD_BF16_LINEAR_BIAS = "bf16_linear_bias"
METHOD_INT4_FUSED_BIAS = "int4_fused_bias"
METHOD_TORCH_REFERENCE = "torch_reference"
METHOD_INT4_PREP = "int4_prep"

GEMM_BENCH_CSV_COLUMNS = (
    "timestamp", "git_commit", "gpu_name", "torch_version", "triton_version",
    "experiment", "method", "layer_name", "M", "N", "K", "group_size",
    "block_m", "block_n", "block_k", "num_warps", "num_stages",
    "warmup_iters", "measurement_iters",
    "median_ms", "mean_ms", "std_ms", "p95_ms", "tflops", "rows_per_second",
    "speedup_vs_bf16",
    "weight_bytes", "packed_weight_bytes", "scale_bytes",
    "total_quantized_bytes", "compression_ratio",
    "vram_peak_allocated_bytes", "vram_peak_reserved_bytes",
)


@dataclass(frozen=True)
class LatencyStats:
    """Агрегаты и сырые времена измерений; VRAM-пики за замеры (не прогрев)."""

    median_ms: float
    mean_ms: float
    std_ms: float
    p95_ms: float
    times_ms: list
    vram_peak_allocated_bytes: int
    vram_peak_reserved_bytes: int


@dataclass(frozen=True)
class GemmCase:
    """Общий вход одного конфигурационного замера: формы и все тензоры на CUDA."""

    n: int
    k: int
    m: int
    group_size: int
    weight: torch.Tensor
    x: torch.Tensor
    scales: torch.Tensor
    packed: torch.Tensor
    bias: torch.Tensor


def summarize_times(times_ms: list) -> tuple:
    """Агрегаты списка времён в мс: (median, mean, std, p95).

    std с ddof=1 и ровно 0.0 при одном замере; p95 — линейная интерполяция
    numpy. Пустой список не поддерживается (исполнители передают >=1 время).
    """
    return (statistics.median(times_ms),
            statistics.fmean(times_ms),
            statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0,
            float(np.percentile(times_ms, 95)))


def measure_latency(fn: Callable[[], object], *, warmup_iters: int,
                    measurement_iters: int) -> LatencyStats:
    """Меряет ``fn`` CUDA events на текущем устройстве: прогрев, затем повторы.

    Каждое измерение — одна операция и синхронизация; прогрев и JIT-компиляция
    в times_ms не попадают. Пики VRAM сбрасываются перед измерениями. События
    пишутся в текущий поток: вызывающий код обязан задать текущее устройство
    (``torch.cuda.set_device``) — иначе замеры на другой карте тихо искажаются.
    """
    for _ in range(warmup_iters):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times_ms = []
    for _ in range(measurement_iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    median_ms, mean_ms, std_ms, p95_ms = summarize_times(times_ms)
    return LatencyStats(
        median_ms=median_ms,
        mean_ms=mean_ms,
        std_ms=std_ms,
        p95_ms=p95_ms,
        times_ms=times_ms,
        vram_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        vram_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )


def make_gemm_case(n: int, k: int, m: int, *, group_size: int = 128,
                   seed: int = 0, device: str = "cuda") -> GemmCase:
    """Кейс с одной исходной матрицей весов для обоих путей и общим X.

    Вес и bias — BF16: целевые слои Llama — BF16 без bias, bias синтетический
    (задокументировано в отчёте этапа). Квантизация считается от BF16-веса.
    Устройство тензоров должно быть текущим CUDA-устройством (контракт
    measure_latency).
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    weight = torch.randn(n, k, generator=generator,
                         device=device).to(torch.bfloat16)
    x = torch.randn(m, k, generator=generator, device=device).to(torch.bfloat16)
    bias = torch.randn(n, generator=generator, device=device).to(torch.bfloat16)
    quantized = quantize_weight_reference(weight, group_size=group_size)
    return GemmCase(n=n, k=k, m=m, group_size=group_size, weight=weight, x=x,
                    scales=quantized.scales,
                    packed=pack_int8_triton(quantized.q), bias=bias)


def effective_tflops(m: int, n: int, k: int, median_ms: float) -> float:
    """Эффективная GEMM-производительность: FLOPs = 2*M*N*K (формула из ТЗ)."""
    return 2 * m * n * k / (median_ms / 1000.0) / 1e12


def rows_per_second(m: int, median_ms: float) -> float:
    """Пропускная способность в строках активаций/с (одна строка = один токен)."""
    return m / (median_ms / 1000.0)
