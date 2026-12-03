"""Triton-кернел симметричной per-group INT4-квантизации весов.

Числовой договор — формула reference (``int4_llm.quantization.reference``,
ТЗ §2): вычисления в FP32, ``scale = amax/7`` (при ``amax = 0`` scale = 1),
округление round-half-to-even, ``clip(Q, -8, 7)``. Кернел обязан давать
``q`` и ``scales`` побитово идентично reference на всех устройствах — на
этом держится неизменность весов, checkpoint и замеров этапов 5–6
(паритет-тесты ``tests/test_quantize_kernel_gpu.py``).

scales пишутся из кернела в FP32, а в store-dtype приводятся средствами
PyTorch в обёртке — тем же преобразованием, что и reference, чтобы класс
расхождений fp32→fp16-конверсии исключать конструкцией. Вход не обязан
быть contiguous (копируется при необходимости, как делает reference);
не-2D, не-плавающий dtype, ``group_size <= 0`` и CPU-вход отбраковываются
(общая валидация ``validate_weight_matrix``). Ограничение адресной
арифметики кернела — формы до 2**31 элементов (как у кернелов упаковки;
для весовых матриц этого проекта запас огромный).

Деление — ``libdevice.div_rn`` (ptx ``div.rn.f32``), округление — ``rint``
(round-half-to-even): обычный ``/`` в Triton даёт fp32-частное до 1 ulp
отличающееся от IEEE до 1 ulp и ломающее tie-случаи (``x/s == k+0.5``) относительно
torch; проверено паритет-тестами.
"""

import logging
from math import ceil

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from int4_llm.quantization.reference import (DEFAULT_SCALE_STORE_DTYPE, QMAX,
                                             QMIN, validate_weight_matrix)

logger = logging.getLogger(__name__)

QMAX_F = tl.constexpr(float(QMAX))
QMIN_F = tl.constexpr(float(QMIN))


@triton.jit
def _quantize_kernel(w_ptr, q_ptr, scales_ptr, k, num_groups, group_size,
                     GROUP: tl.constexpr):
    """Одна программа квантует группу из group_size элементов одной строки."""
    pid = tl.program_id(0)
    row = pid // num_groups
    group = pid % num_groups
    lane = tl.arange(0, GROUP)
    offs = group * group_size + lane
    mask = (lane < group_size) & (offs < k)
    w = tl.load(w_ptr + row * k + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(w), axis=0)
    scale = tl.where(amax > 0.0, libdevice.div_rn(amax, QMAX_F), 1.0)
    rounded = tl.clamp(libdevice.rint(libdevice.div_rn(w, scale)), QMIN_F, QMAX_F)
    tl.store(q_ptr + row * k + offs, rounded.to(tl.int8), mask=mask)
    tl.store(scales_ptr + pid, scale)


def _validate_cuda_weight(weight: torch.Tensor, group_size: int) -> None:
    validate_weight_matrix(weight, group_size)
    if not weight.is_cuda:
        error = "Triton-кернел квантизации требует CUDA-тензор весов"
        logger.error(error)
        raise ValueError(error)


def quantize_weight_triton(weight: torch.Tensor,
                           group_size: int = 128,
                           scale_dtype: torch.dtype = DEFAULT_SCALE_STORE_DTYPE,
                           ) -> tuple[torch.Tensor, torch.Tensor]:
    """Квантует CUDA-матрицу [N, K] кернелом; возвращает (q int8, scales).

    Побитово идентичен ``quantize_weight_reference`` при тех же входах.
    """
    _validate_cuda_weight(weight, group_size)
    if not weight.is_contiguous():
        weight = weight.contiguous()
    n_rows, k_cols = weight.shape
    num_groups = ceil(k_cols / group_size)
    q = torch.empty(n_rows, k_cols, dtype=torch.int8, device=weight.device)
    scales_f32 = torch.empty(n_rows, num_groups, dtype=torch.float32,
                             device=weight.device)
    _quantize_kernel[(n_rows * num_groups,)](
        weight, q, scales_f32, k_cols, num_groups, group_size,
        GROUP=triton.next_power_of_2(group_size))
    return q, scales_f32.to(scale_dtype)
