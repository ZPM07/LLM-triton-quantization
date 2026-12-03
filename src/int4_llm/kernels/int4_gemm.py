"""Triton INT4 GEMM: ``X @ dequant(W_q).T`` с fused распаковкой (этап 3).

Считает ``y[M, N] = x[M, K] @ W.T`` для BF16-активаций и весов, хранящихся
packed INT4 (layout — контракт ТЗ §3.3, единый с
``int4_llm.quantization.pack``). Полный dequantized W в global memory не
создаётся: кернел загружает блоки packed-весов, извлекает signed INT4 со
знаковым расширением, умножает на scale своей группы K и строки, приводит
к BF16 и выполняет ``tl.dot`` с FP32-аккумуляцией (не native INT4 Tensor
Core GEMM, ТЗ §2.1).

Применение scale по группам: блокировка ``group_size % BLOCK_K == 0``
гарантирует, что ни один блок K не пересекает границу группы, — каждый блок
умножается на scale именно своей группы (критическое требование ТЗ §5).
Для хвостовой неполной группы берётся её индекс, ошибки не даёт.

Ограничение: адресная арифметика int32 — формы матриц до 2**31 элементов
(для весовых матриц этого проекта с запасом).
"""

import logging
from math import ceil

import torch
import triton
import triton.language as tl

from int4_llm.quantization.pack import (INT32_ITEMS_PER_UNIT,
                                        INT8_ITEMS_PER_UNIT, unpack_int32,
                                        unpack_int8, validate_packed)
from int4_llm.quantization.reference import dequantize_weight_reference

logger = logging.getLogger(__name__)

DEFAULT_BLOCK_M = 64
DEFAULT_BLOCK_N = 64
DEFAULT_BLOCK_K = 64
DEFAULT_NUM_WARPS = 4
DEFAULT_NUM_STAGES = 4


def _fail(message: str) -> ValueError:
    logger.error(message)
    return ValueError(message)


@triton.jit
def _int4_gemm_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, b_ptr,
    m, n, k, num_groups, group_size,
    stride_xm, stride_wn, stride_ym,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ITEMS_PER_UNIT: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    """Один tile [BLOCK_M, BLOCK_N]: fused unpack -> scale -> BF16 tl.dot."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < m
    mask_n = offs_n < n
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_K)
    for kb in range(0, tl.cdiv(k, BLOCK_K) * BLOCK_K, BLOCK_K):
        elem = kb + offs_k
        mask_k = elem < k
        a = tl.load(x_ptr + offs_m[:, None] * stride_xm + elem[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        unit = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + (elem // ITEMS_PER_UNIT)[None, :],
            mask=mask_n[:, None] & mask_k[None, :], other=0).to(tl.int32)
        shift = (elem % ITEMS_PER_UNIT) * 4
        if ITEMS_PER_UNIT == 2:
            nibble = ((unit & 0xFF) >> shift) & 0xF
        else:
            nibble = (unit >> shift) & 0xF
        signed = tl.where(nibble < 8, nibble, nibble - 16)
        group = kb // group_size
        scale = tl.load(s_ptr + offs_n * num_groups + group,
                        mask=mask_n, other=0.0).to(tl.float32)
        b = (signed.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
        acc += tl.dot(a, tl.trans(b))
    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc += bias[None, :]
    y = acc.to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :], y,
             mask=mask_m[:, None] & mask_n[None, :])


def _resolve_items_per_unit(packed_w: torch.Tensor) -> tuple[int, str]:
    if packed_w.dtype == torch.int8:
        return INT8_ITEMS_PER_UNIT, "int8"
    if packed_w.dtype == torch.int32:
        return INT32_ITEMS_PER_UNIT, "int32"
    raise _fail(f"packed_w должен быть int8 или int32, получен {packed_w.dtype}")


def _resolve_and_validate_packed(packed_w: torch.Tensor, n: int, k: int) -> int:
    """Проверяет packed-формат (§3.3) и сверяет строки с N; возвращает items_per_unit."""
    items_per_unit, format_name = _resolve_items_per_unit(packed_w)
    rows = validate_packed(packed_w, k, items_per_unit=items_per_unit,
                           dtype=packed_w.dtype, format_name=format_name)
    if rows != n:
        raise _fail(f"packed_w содержит {rows} строк, ожидалось N={n}")
    return items_per_unit


def _validate_tile_size(block: int, name: str) -> None:
    if block < 16 or block & (block - 1):
        raise _fail(f"{name}={block} должен быть степенью двойки не меньше 16")


def _validate_gemm_inputs(x: torch.Tensor, packed_w: torch.Tensor,
                          scales: torch.Tensor, n: int, k: int,
                          group_size: int, block_m: int, block_n: int,
                          block_k: int, output_dtype: torch.dtype,
                          bias: torch.Tensor | None) -> int:
    """Проверяет аргументы GEMM; логические проверки до обращений к device.

    Возвращает items_per_unit packed-формата.
    """
    if group_size <= 0:
        raise _fail(f"group_size должен быть положительным, получен {group_size}")
    _validate_tile_size(block_m, "block_m")
    _validate_tile_size(block_n, "block_n")
    _validate_tile_size(block_k, "block_k")
    if group_size % block_k != 0:
        raise _fail(f"block_k={block_k} должен делить group_size={group_size}: "
                    "иначе блок K пересечёт границу группы scale")
    if x.ndim != 2 or x.shape[1] != k:
        raise _fail(f"Ожидается x формы [M, {k}], получена форма {tuple(x.shape)}")
    if x.dtype != torch.bfloat16:
        raise _fail(f"Ожидаются BF16-активации, получен {x.dtype}")
    items_per_unit = _resolve_and_validate_packed(packed_w, n, k)
    if scales.ndim != 2 or tuple(scales.shape) != (n, ceil(k / group_size)):
        raise _fail(f"scales {tuple(scales.shape)} не соответствуют "
                    f"N={n}, K={k} при group_size={group_size}")
    if not scales.is_floating_point():
        raise _fail(f"scales должен быть плавающего типа, получен {scales.dtype}")
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != n:
            raise _fail(f"bias должен быть формы [{n}], "
                        f"получена форма {tuple(bias.shape)}")
        if bias.dtype != output_dtype:
            raise _fail(f"bias должен быть dtype {output_dtype}, "
                        f"получен {bias.dtype}")
    checked = ((x, "x"), (packed_w, "packed_w"), (scales, "scales"))
    if bias is not None:
        checked += ((bias, "bias"),)
    for tensor, name in checked:
        if not tensor.is_contiguous():
            raise _fail(f"{name} должен быть contiguous (stride строки равен "
                        "его последней размерности)")
    for tensor, name in checked:
        if not tensor.is_cuda:
            raise _fail(f"Triton GEMM требует CUDA-тензор {name}")
    return items_per_unit


def int4_gemm(x: torch.Tensor, packed_w: torch.Tensor, scales: torch.Tensor,
              n: int, k: int, group_size: int = 128,
              output_dtype: torch.dtype = torch.bfloat16,
              bias: torch.Tensor | None = None, *,
              block_m: int = DEFAULT_BLOCK_M, block_n: int = DEFAULT_BLOCK_N,
              block_k: int = DEFAULT_BLOCK_K,
              num_warps: int = DEFAULT_NUM_WARPS,
              num_stages: int = DEFAULT_NUM_STAGES) -> torch.Tensor:
    """Возвращает ``x @ dequant(packed_w).T`` формы [M, N] без dequantized W.

    Args:
        x: активации [M, K], BF16, CUDA, contiguous.
        packed_w: веса W [N, K] в packed INT4 (int8 или int32, контракт §3.3).
        scales: [N, ceil(K / group_size)], FP16-хранилище (или иной float).
        n: количество строк W (столбцов выхода).
        k: количество столбцов W (внутренняя размерность).
        group_size: размер группы квантизации вдоль K.
        output_dtype: dtype выхода, по умолчанию BF16.
        bias: смещение [N] dtype output_dtype (CUDA, contiguous) —
            прибавляется к FP32-аккумуляции до округления, как epilogue
            F.linear; None — без смещения.
        block_m: высота tile по M, степень двойки не меньше 16.
        block_n: ширина tile по N, степень двойки не меньше 16.
        block_k: глубина tile по K; должен делить group_size, чтобы блок
            никогда не пересекал границу группы scale.
        num_warps: warps на программу.
        num_stages: конвейерных стадий загрузки.
    """
    items_per_unit = _validate_gemm_inputs(x, packed_w, scales, n, k,
                                           group_size, block_m, block_n,
                                           block_k, output_dtype, bias)
    m = x.shape[0]
    y = torch.empty(m, n, dtype=output_dtype, device=x.device)
    if m == 0 or n == 0:
        return y
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _int4_gemm_kernel[grid](
        x, packed_w, scales, y, bias,
        m, n, k, scales.shape[1], group_size,
        x.stride(0), packed_w.stride(0), y.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        ITEMS_PER_UNIT=items_per_unit, HAS_BIAS=bias is not None,
        num_warps=num_warps, num_stages=num_stages)
    return y


def _prepare_reference_inputs(x: torch.Tensor, packed_w: torch.Tensor,
                              scales: torch.Tensor, n: int, k: int,
                              group_size: int) -> tuple[torch.Tensor, torch.Tensor,
                                                        torch.Tensor]:
    """Общая подготовка reference-путей: валидация, unpack, единый device.

    Возвращает (x, q, scales) на device packed_w.
    """
    if group_size <= 0:
        raise _fail(f"group_size должен быть положительным, получен {group_size}")
    if x.ndim != 2 or x.shape[1] != k:
        raise _fail(f"Ожидается x формы [M, {k}], получена форма {tuple(x.shape)}")
    items_per_unit = _resolve_and_validate_packed(packed_w, n, k)
    device = packed_w.device
    q = (unpack_int8(packed_w, k) if items_per_unit == INT8_ITEMS_PER_UNIT
         else unpack_int32(packed_w, k))
    return x.to(device), q, scales.to(device)


def int4_gemm_reference(x: torch.Tensor, packed_w: torch.Tensor,
                        scales: torch.Tensor, n: int, k: int,
                        group_size: int = 128,
                        output_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Эталон корректности Triton-пути: unpack, dequantize, ``X @ W.T``.

    Семантика операндов совпадает с кернелом: восстановленный вес округляется
    к BF16 (как b = (q*scale).to(bf16) перед tl.dot), FP32-матму считается по
    расширенным BF16-значениям, результат округляется к output_dtype.
    Округление операндов не зависит от output_dtype. Материализует полный
    dequantized W — только для сверки, не для продакшена. Все тензоры
    приводятся к device packed_w.
    """
    x, q, scales = _prepare_reference_inputs(x, packed_w, scales, n, k, group_size)
    weight_fp32 = dequantize_weight_reference(q, scales, (n, k),
                                              group_size=group_size)
    weight_bf16 = weight_fp32.to(torch.bfloat16)
    # Эталон копит в FP32: дефолтный cuBLAS BF16-GEMM допускается к BF16-редукции
    # частичных сумм (allow_bf16_reduced_precision_reduction=True), из-за чего
    # сам шумит на ULP-масштабе выхода и не годится как детерминированный oracle.
    result = x.to(torch.float32) @ weight_bf16.to(torch.float32).t()
    return result.to(output_dtype)


def int4_gemm_fp32_diagnostic(x: torch.Tensor, packed_w: torch.Tensor,
                              scales: torch.Tensor, n: int, k: int,
                              group_size: int = 128) -> torch.Tensor:
    """Диагностический FP32-reference: квантизованные веса БЕЗ BF16-округления.

    Отличается от int4_gemm_reference только отсутствием округления
    восстановленного веса к BF16: позволяет отделить ошибку квантизации и
    деquantize от BF16-округления операндов GEMM. Для сверки Triton-пути с
    допуском использовать НЕЛЬЗЯ — у него другая семантика операндов.
    Возвращает FP32.
    """
    x, q, scales = _prepare_reference_inputs(x, packed_w, scales, n, k, group_size)
    weight_fp32 = dequantize_weight_reference(q, scales, (n, k),
                                              group_size=group_size)
    return x.to(torch.float32) @ weight_fp32.t()
