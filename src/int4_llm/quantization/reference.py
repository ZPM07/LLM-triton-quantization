"""PyTorch reference симметричной per-group INT4-квантизации весов.

Формула для группы g строки n (вычисления в FP32):
    a = max |W[n, k]| по k из группы;
    s = a / 7 при a > 0, иначе s = 1;
    Q = clip(round(W / s), -8, 7), round — torch.round (round-half-to-even);
    W_hat = Q * s (умножение на сохранённые scales, они приводятся к FP32).

Из-за деления amax на 7 формула даёт |Q| <= 7 и значение -8 не порождает;
формат хранения signed INT4 (two's complement) допускает весь [-8, 7],
и деквантизация корректно обрабатывает Q = -8. Q хранится в torch.int8,
упаковка в nibble выполняется отдельно.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import ceil
from typing import Any

import torch

logger = logging.getLogger(__name__)

QMIN = -8
QMAX = 7
SCALE_COMPUTE_DTYPE = torch.float32
DEFAULT_SCALE_STORE_DTYPE = torch.float16


@dataclass(frozen=True)
class QuantizedWeightReference:
    q: torch.Tensor
    scales: torch.Tensor
    original_shape: tuple[int, ...]
    original_dtype: torch.dtype
    group_size: int = 128
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuantizationErrorMetrics:
    mae: float
    rmse: float
    max_abs_error: float


def validate_weight_matrix(weight: torch.Tensor, group_size: int) -> None:
    """Общая валидация входа квантизации: contract единый для reference и кернела."""
    if weight.ndim != 2:
        error = f"Ожидается 2D матрица весов, получена форма {tuple(weight.shape)}"
        logger.error(error)
        raise ValueError(error)
    if group_size <= 0:
        error = f"group_size должен быть положительным, получен {group_size}"
        logger.error(error)
        raise ValueError(error)
    if not weight.is_floating_point():
        error = f"Ожидаются веса с плавающей точкой, получен dtype {weight.dtype}"
        logger.error(error)
        raise ValueError(error)


def quantize_weight_reference(weight: torch.Tensor, group_size: int = 128,
                              scale_dtype: torch.dtype = DEFAULT_SCALE_STORE_DTYPE,
                              ) -> QuantizedWeightReference:
    """Квантует 2D матрицу весов [N, K] симметрично per-group вдоль K."""
    validate_weight_matrix(weight, group_size)

    n_rows, k_cols = weight.shape
    num_groups = ceil(k_cols / group_size)
    padded_k = num_groups * group_size
    weight_fp32 = weight.to(SCALE_COMPUTE_DTYPE)
    if padded_k != k_cols:
        weight_fp32 = torch.nn.functional.pad(weight_fp32, (0, padded_k - k_cols))

    grouped = weight_fp32.reshape(n_rows, num_groups, group_size)
    amax = grouped.abs().amax(dim=-1, keepdim=True)
    # Деление tensor/tensor, а не на python-скаляр: на CUDA скалярное деление
    # — умножение на обратную величину и даёт другие ulp, чем на CPU; квант
    # обязан совпадать на обоих устройствах побитово.
    qmax_tensor = torch.full_like(amax, float(QMAX))
    scale_fp32 = torch.where(amax > 0, amax / qmax_tensor, torch.ones_like(amax))

    quantized = torch.round(grouped / scale_fp32).clamp(QMIN, QMAX)
    scales = scale_fp32.squeeze(-1).to(scale_dtype)

    metadata = {
        "method": "symmetric_per_group",
        "qmin": QMIN,
        "qmax": QMAX,
        "rounding": "round_half_to_even",
        "scale_compute_dtype": str(SCALE_COMPUTE_DTYPE),
        "scale_store_dtype": str(scale_dtype),
        "num_groups": num_groups,
        "padded_k": padded_k,
    }
    return QuantizedWeightReference(
        q=quantized.reshape(n_rows, padded_k)[:, :k_cols].to(torch.int8),
        scales=scales,
        original_shape=(n_rows, k_cols),
        original_dtype=weight.dtype,
        group_size=group_size,
        metadata=metadata,
    )


def dequantize_weight_reference(source: QuantizedWeightReference | torch.Tensor,
                                scales: torch.Tensor | None = None,
                                original_shape: tuple[int, ...] | None = None,
                                *, group_size: int = 128,
                                output_dtype: torch.dtype | None = None,
                                ) -> torch.Tensor:
    """Восстанавливает веса Q * scales.

    Первый аргумент — QuantizedWeightReference или пара (q, scales [, original_shape]).
    Без reference dtype выхода — output_dtype, по умолчанию FP32.
    """
    if isinstance(source, QuantizedWeightReference):
        q = source.q
        scales_tensor = source.scales
        original_shape = source.original_shape
        output_dtype = output_dtype or source.original_dtype
    else:
        q = source
        if scales is None:
            error = "Для tensor-входа обязательны scales"
            logger.error(error)
            raise ValueError(error)
        scales_tensor = scales
        if original_shape is None:
            error = "Для tensor-входа обязательна original_shape"
            logger.error(error)
            raise ValueError(error)
        output_dtype = output_dtype or SCALE_COMPUTE_DTYPE

    if q.ndim != 2 or scales_tensor.ndim != 2:
        error = (f"Ожидаются 2D q и scales, получены формы "
                 f"{tuple(q.shape)} и {tuple(scales_tensor.shape)}")
        logger.error(error)
        raise ValueError(error)
    n_rows, k_cols = original_shape
    expected_groups = ceil(k_cols / group_size)
    if tuple(scales_tensor.shape) != (q.shape[0], expected_groups) or q.shape[1] != k_cols:
        error = (f"scales {tuple(scales_tensor.shape)} не соответствуют q "
                 f"{tuple(q.shape)} и original_shape {original_shape} при "
                 f"group_size={group_size}")
        logger.error(error)
        raise ValueError(error)

    scales_fp32 = scales_tensor.to(SCALE_COMPUTE_DTYPE)
    scales_full = scales_fp32.repeat_interleave(group_size, dim=1)[:, :k_cols]
    restored = q.to(torch.float32) * scales_full
    return restored.to(output_dtype)


def compute_quantization_error(weight: torch.Tensor,
                               reconstructed: torch.Tensor) -> QuantizationErrorMetrics:
    """MAE, RMSE и max |ошибки| между исходными и восстановленными весами (в FP32)."""
    if weight.shape != reconstructed.shape:
        error = (f"Формы не совпадают: {tuple(weight.shape)} и "
                 f"{tuple(reconstructed.shape)}")
        logger.error(error)
        raise ValueError(error)
    diff = (weight.to(SCALE_COMPUTE_DTYPE)
            - reconstructed.to(SCALE_COMPUTE_DTYPE)).abs()
    return QuantizationErrorMetrics(
        mae=float(diff.mean()),
        rmse=float(diff.square().mean().sqrt()),
        max_abs_error=float(diff.max()) if diff.numel() else 0.0,
    )
