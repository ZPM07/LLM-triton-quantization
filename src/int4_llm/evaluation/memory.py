"""Учёт объёма памяти packed-представления INT4 (ТЗ §3.5).

Считает теоретические размеры для матрицы весов [N, K]: исходные 16-битные
веса, packed INT8/INT32, scales и padding-нибблы. Общий размер квантизован-
ного представления = packed weights + scales (метаданные shapes/strides
пренебрежимо малы и не учитываются).
"""

import logging
from dataclasses import dataclass
from math import ceil

logger = logging.getLogger(__name__)

BITS_PER_NIBBLE = 4


@dataclass(frozen=True)
class PackedMemoryStats:
    """Размеры в байтах; padding_bits — нулевые нибблы в хвосте строк."""

    original_bytes: int
    packed_int8_bytes: int
    packed_int32_bytes: int
    scale_bytes: int
    padding_bits_int8: int
    padding_bits_int32: int
    total_int8_bytes: int
    total_int32_bytes: int
    compression_ratio_int8: float
    compression_ratio_int32: float


def packing_memory_stats(n: int, k: int, group_size: int = 128, *,
                         original_itemsize: int = 2,
                         scale_itemsize: int = 2) -> PackedMemoryStats:
    """Возвращает объёмы памяти packed-представления матрицы [N, K].

    original_itemsize/scale_itemsize — байты на элемент (2 = fp16/bf16).
    """
    if n <= 0 or k <= 0:
        error = f"Ожидаются положительные N и K, получены N={n}, K={k}"
        logger.error(error)
        raise ValueError(error)
    if group_size <= 0:
        error = f"group_size должен быть положительным, получен {group_size}"
        logger.error(error)
        raise ValueError(error)

    original_bytes = n * k * original_itemsize
    packed_int8_bytes = n * ceil(k / 2)
    packed_int32_bytes = n * ceil(k / 8) * 4
    scale_bytes = n * ceil(k / group_size) * scale_itemsize
    padding_bits_int8 = n * (2 * ceil(k / 2) - k) * BITS_PER_NIBBLE
    padding_bits_int32 = n * (8 * ceil(k / 8) - k) * BITS_PER_NIBBLE

    total_int8_bytes = packed_int8_bytes + scale_bytes
    total_int32_bytes = packed_int32_bytes + scale_bytes
    return PackedMemoryStats(
        original_bytes=original_bytes,
        packed_int8_bytes=packed_int8_bytes,
        packed_int32_bytes=packed_int32_bytes,
        scale_bytes=scale_bytes,
        padding_bits_int8=padding_bits_int8,
        padding_bits_int32=padding_bits_int32,
        total_int8_bytes=total_int8_bytes,
        total_int32_bytes=total_int32_bytes,
        compression_ratio_int8=original_bytes / total_int8_bytes,
        compression_ratio_int32=original_bytes / total_int32_bytes,
    )
