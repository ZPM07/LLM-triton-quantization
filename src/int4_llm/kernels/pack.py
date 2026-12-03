"""Triton-кернелы упаковки и распаковки signed INT4 (этап 2).

Layout, nibble order и padding — единые с PyTorch reference
(``int4_llm.quantization.pack``, ТЗ §3.3): INT8 — два INT4 на байт
(чётный индекс — младший nibble), INT32 — восемь INT4 на слово (меньший
индекс — младший nibble), строки packed-тензоров contiguous (stride =
packed_k), хвост строки дополняется нулевыми nibble'ами, распаковке нужен
логический K. Входные проверки общие с reference плюс требование CUDA и
contiguous. Ограничение: адресная арифметика кернелов int32 — формы
матриц до 2**31 элементов (для весовых матриц этого проекта с запасом).

Назначение unpack-кернелов — тестирование и отладка; GEMM (этап 3)
распаковывает nibble'ы сам.
"""

import logging
from math import ceil

import torch
import triton
import triton.language as tl

from int4_llm.quantization.pack import (INT32_ITEMS_PER_UNIT,
                                        INT8_ITEMS_PER_UNIT, validate_int4,
                                        validate_packed)

logger = logging.getLogger(__name__)

BLOCK_ELEMS = 1024


def _validate_cuda_q(q: torch.Tensor) -> tuple[int, int]:
    n, k = validate_int4(q)
    if not q.is_cuda:
        error = "Triton-кернел упаковки требует CUDA-тензор Q"
        logger.error(error)
        raise ValueError(error)
    if not q.is_contiguous():
        error = "Q должен быть contiguous (stride строки равен K)"
        logger.error(error)
        raise ValueError(error)
    return n, k


def _validate_cuda_packed(packed: torch.Tensor, k: int, *, items_per_unit: int,
                          dtype: torch.dtype, format_name: str) -> int:
    n = validate_packed(packed, k, items_per_unit=items_per_unit,
                        dtype=dtype, format_name=format_name)
    if not packed.is_cuda:
        error = "Triton-кернел распаковки требует CUDA-тензор packed"
        logger.error(error)
        raise ValueError(error)
    if not packed.is_contiguous():
        error = "packed-тензор должен быть contiguous (stride строки равен packed_k)"
        logger.error(error)
        raise ValueError(error)
    return n


@triton.jit
def _pack_kernel(q_ptr, out_ptr, k, packed_k, total,
                 ITEMS_PER_UNIT: tl.constexpr, BLOCK: tl.constexpr):
    """Общий кернел упаковки: ITEMS_PER_UNIT элементов строки в один packed-элемент."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    row = offs // packed_k
    unit = offs % packed_k
    col0 = unit * ITEMS_PER_UNIT
    base = row * k + col0
    word = tl.zeros([BLOCK], dtype=tl.int32)
    for i in tl.static_range(ITEMS_PER_UNIT):
        valid = mask & (col0 + i < k)
        value = tl.load(q_ptr + base + i, mask=valid, other=0).to(tl.int32)
        word |= (value & 0xF) << (4 * i)
    tl.store(out_ptr + offs, word.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _unpack_kernel(p_ptr, out_ptr, k, packed_k, total,
                   ITEMS_PER_UNIT: tl.constexpr, BLOCK: tl.constexpr):
    """Общий кернел распаковки: signed int4 из nibble с номером (col mod ITEMS_PER_UNIT)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    row = offs // k
    col = offs % k
    unit = row * packed_k + col // ITEMS_PER_UNIT
    shift = 4 * (col % ITEMS_PER_UNIT)
    nibble = (tl.load(p_ptr + unit, mask=mask, other=0).to(tl.int32) >> shift) & 0xF
    signed = tl.where(nibble < 8, nibble, nibble - 16).to(tl.int8)
    tl.store(out_ptr + offs, signed, mask=mask)


def _pack_cuda(q: torch.Tensor, items_per_unit: int, out_dtype: torch.dtype,
               ) -> torch.Tensor:
    n, k = _validate_cuda_q(q)
    packed_k = ceil(k / items_per_unit)
    packed = torch.empty(n, packed_k, dtype=out_dtype, device=q.device)
    total = packed.numel()
    _pack_kernel[(triton.cdiv(total, BLOCK_ELEMS),)](
        q, packed, k, packed_k, total,
        ITEMS_PER_UNIT=items_per_unit, BLOCK=BLOCK_ELEMS)
    return packed


def _unpack_cuda(packed: torch.Tensor, k: int, items_per_unit: int,
                 dtype: torch.dtype, format_name: str) -> torch.Tensor:
    n = _validate_cuda_packed(packed, k, items_per_unit=items_per_unit,
                              dtype=dtype, format_name=format_name)
    q = torch.empty(n, k, dtype=torch.int8, device=packed.device)
    total = q.numel()
    _unpack_kernel[(triton.cdiv(total, BLOCK_ELEMS),)](
        packed, q, k, packed.shape[1], total,
        ITEMS_PER_UNIT=items_per_unit, BLOCK=BLOCK_ELEMS)
    return q


def pack_int8_triton(q: torch.Tensor) -> torch.Tensor:
    """Упаковывает CUDA Q [N, K] в int8 [N, ceil(K/2)] (побитово как pack_int8)."""
    return _pack_cuda(q, INT8_ITEMS_PER_UNIT, torch.int8)


def unpack_int8_triton(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Распаковывает CUDA int8 [N, ceil(K/2)] в Q [N, K] (побитово как unpack_int8)."""
    return _unpack_cuda(packed, k, INT8_ITEMS_PER_UNIT, torch.int8, "int8")


def pack_int32_triton(q: torch.Tensor) -> torch.Tensor:
    """Упаковывает CUDA Q [N, K] в int32 [N, ceil(K/8)] (побитово как pack_int32)."""
    return _pack_cuda(q, INT32_ITEMS_PER_UNIT, torch.int32)


def unpack_int32_triton(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Распаковывает CUDA int32 [N, ceil(K/8)] в Q [N, K] (побитово как unpack_int32)."""
    return _unpack_cuda(packed, k, INT32_ITEMS_PER_UNIT, torch.int32, "int32")
