"""``QuantLinear`` — слой ``nn.Linear`` на packed INT4-весах и Triton GEMM.

Веса хранятся в контракте ТЗ §3.3: packed int8 ``[N, ceil(K/2)]`` и scales
FP16 ``[N, ceil(K/group_size)]``; full-precision вес после конвертации не
хранится (в debug-режиме — непостоянный buffer, вне state_dict). Вход любой
размерности ``[..., K]``: leading-размеры сворачиваются в ``M``, вызывается
GEMM, форма восстанавливается (задача 7 этапа 5).

CUDA-входы считают ``int4_llm.kernels.int4_gemm.int4_gemm`` (fused dequant +
BF16 ``tl.dot``); на CPU слой считает тот же контракт torch-эталонами
(``int4_gemm_reference`` с bias-эпилогом) — это путь тестов и отладки, а не
подмена кернела в замерах. Слой inference-only: buffers без ``requires_grad``,
backward не реализован (задача 9).
"""

import logging
from math import ceil

import torch
from torch import nn

from int4_llm.kernels.int4_gemm import int4_gemm, int4_gemm_reference
from int4_llm.kernels.pack import pack_int8_triton
from int4_llm.kernels.quantize import quantize_weight_triton
from int4_llm.quantization.pack import pack_int8
from int4_llm.quantization.reference import quantize_weight_reference

logger = logging.getLogger(__name__)


class QuantLinear(nn.Module):
    """Linear ``y = x @ W^T + b`` с W в packed INT4 (симметричная per-group)."""

    def __init__(self, in_features: int, out_features: int, *,
                 group_size: int = 128, bias: bool = False,
                 dtype: torch.dtype = torch.bfloat16,
                 device: torch.device | str | None = None,
                 tiling: dict | None = None):
        """Создаёт слой с пустыми buffers контракта; данные — из from_linear
        или load_state_dict. Buffers размещаются на ``device`` (по умолчанию
        текущий). ``tiling`` — параметры тайлинга Triton-кернела
        (пустой dict — дефолты кернела)."""
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            message = (f"Размеры слоя должны быть положительными, "
                       f"получены {in_features}x{out_features}")
            logger.error(message)
            raise ValueError(message)
        if group_size <= 0:
            message = (f"group_size должен быть положительным, "
                       f"получен {group_size}")
            logger.error(message)
            raise ValueError(message)
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.dtype = dtype
        self.tiling = dict(tiling or {})
        self.register_buffer(
            "packed_weight",
            torch.empty(out_features, ceil(in_features / 2), dtype=torch.int8,
                        device=device))
        self.register_buffer(
            "scales",
            torch.empty(out_features, ceil(in_features / group_size),
                        dtype=torch.float16, device=device))
        self.register_buffer(
            "bias",
            torch.empty(out_features, dtype=dtype, device=device)
            if bias else None)
        self.register_buffer("original_weight_debug", None, persistent=False)

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, group_size: int = 128,
                    debug_keep_original: bool = False,
                    tiling: dict | None = None) -> "QuantLinear":
        """Квантует и упаковывает веса ``nn.Linear`` в QuantLinear.

        На CUDA квантизация идёт Triton-кернелом, упаковка — Triton-кернелом
        этапа 2; на CPU оба шага — reference (побитовая идентичность путей —
        паритет-тесты кернелов). Исходные веса в объект не
        попадают; при ``debug_keep_original`` сохраняются непостоянным
        buffer'ом ``original_weight_debug`` (вне state_dict/checkpoint).
        ``tiling`` — параметры тайлинга Triton-кернела (см. __init__).
        """
        if not isinstance(linear, nn.Linear):
            message = f"Ожидается nn.Linear, получен {type(linear).__name__}"
            logger.error(message)
            raise ValueError(message)
        weight = linear.weight.detach()
        if not weight.is_floating_point():
            message = (f"Ожидаются веса с плавающей точкой, "
                       f"получен {weight.dtype}")
            logger.error(message)
            raise ValueError(message)
        layer = cls(linear.in_features, linear.out_features,
                    group_size=group_size, bias=linear.bias is not None,
                    dtype=weight.dtype, device=weight.device, tiling=tiling)
        if weight.is_cuda:
            q, scales = quantize_weight_triton(weight, group_size=group_size)
            layer.packed_weight.copy_(pack_int8_triton(q))
            layer.scales.copy_(scales)
        else:
            quantized = quantize_weight_reference(weight, group_size=group_size)
            layer.packed_weight.copy_(pack_int8(quantized.q))
            layer.scales.copy_(quantized.scales)
        if linear.bias is not None:
            layer.bias.copy_(linear.bias.detach())
        if debug_keep_original:
            layer.original_weight_debug = weight.clone()
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Считает GEMM по последним двум размерностям, leading dims сохраняет."""
        if x.shape[-1] != self.in_features:
            message = (f"Ожидается последняя размерность {self.in_features}, "
                       f"получена форма {tuple(x.shape)}")
            logger.error(message)
            raise ValueError(message)
        if x.device != self.packed_weight.device:
            message = (f"Вход на {x.device}, веса слоя на "
                       f"{self.packed_weight.device} — вход и веса должны быть "
                       f"на одном устройстве")
            logger.error(message)
            raise ValueError(message)
        leading = x.shape[:-1]
        flat = x.reshape(-1, self.in_features).contiguous()
        if self.packed_weight.is_cuda:
            out = int4_gemm(flat, self.packed_weight, self.scales,
                            self.out_features, self.in_features,
                            group_size=self.group_size,
                            output_dtype=self.dtype, bias=self.bias,
                            **self.tiling)
        else:
            out = self._cpu_reference(flat)
        return out.view(*leading, self.out_features)

    def _cpu_reference(self, flat: torch.Tensor) -> torch.Tensor:
        """CPU-путь: эталонная семантика кернела, bias до округления к выходу."""
        if self.bias is None:
            return int4_gemm_reference(flat, self.packed_weight, self.scales,
                                       self.out_features, self.in_features,
                                       group_size=self.group_size,
                                       output_dtype=self.dtype)
        weight = int4_gemm_reference(
            flat, self.packed_weight, self.scales, self.out_features,
            self.in_features, group_size=self.group_size,
            output_dtype=torch.float32)
        return (weight + self.bias.to(torch.float32)).to(self.dtype)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, bias={self.bias is not None}, "
                f"group_size={self.group_size}, quant=int4-packed")
