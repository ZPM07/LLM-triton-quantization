"""PyTorch reference упаковки signed INT4 в INT8 и INT32 (ТЗ §3.3).

Layout (единственный для reference, Triton-кернелов, GEMM и тестов):

- Вход ``Q`` — int8 матрица ``[N, K]`` со значениями ``[-8, 7]``; nibble
  элемента: ``u = Q & 0xF`` (two's complement).
- INT8: packed ``[N, ceil(K / 2)]`` (torch.int8, байты знаковые — значимы
  биты). Элемент ``2j`` — младший nibble байта ``j``, ``2j + 1`` — старший:
  ``P[j] = u[2j] | (u[2j + 1] << 4)``.
- INT32: packed ``[N, ceil(K / 8)]`` (torch.int32). Элемент ``8j + i`` —
  nibble ``i`` слова ``j`` (``i = 0`` — младший nibble).
- Упаковка идёт независимо по строкам вдоль K; обе packed формы
  row-major contiguous, stride строки равен packed_k.
- Padding: если ``K`` не кратно 2 (или 8), последние nibble'ы строки
  дописываются нулями; при распаковке они отбрасываются по логическому
  ``K``, поэтому распаковке нужен исходный ``K``.
- Распаковка: ``u < 8 -> u``, ``u >= 8 -> u - 16`` (sign extension).

Значения ``Q`` вне ``[-8, 7]`` недопустимы и отбраковываются: они дали бы
неоднозначную упаковку (старшие биты потеряны).
"""

import logging
from math import ceil

import torch

logger = logging.getLogger(__name__)

QMIN = -8
QMAX = 7
INT8_ITEMS_PER_UNIT = 2
INT32_ITEMS_PER_UNIT = 8
NIBBLE_MASK = 0xF


def validate_int4(q: torch.Tensor) -> tuple[int, int]:
    """Проверяет формат Q (2D int8, непустая, значения в [-8, 7]). Возвращает (N, K)."""
    if q.ndim != 2:
        error = f"Ожидается 2D матрица Q, получена форма {tuple(q.shape)}"
        logger.error(error)
        raise ValueError(error)
    if q.dtype != torch.int8:
        error = f"Ожидается Q dtype torch.int8, получен {q.dtype}"
        logger.error(error)
        raise ValueError(error)
    if q.numel() == 0:
        error = "Пустая матрица Q не упаковывается"
        logger.error(error)
        raise ValueError(error)
    if bool((q < QMIN).any()) or bool((q > QMAX).any()):
        error = f"Значения Q вне диапазона [{QMIN}, {QMAX}]"
        logger.error(error)
        raise ValueError(error)
    return int(q.shape[0]), int(q.shape[1])


def validate_packed(packed: torch.Tensor, k: int, *, items_per_unit: int,
                    dtype: torch.dtype, format_name: str) -> int:
    """Проверяет packed-тензор формата items_per_unit против логического K. Возвращает N."""
    if packed.ndim != 2 or packed.dtype != dtype:
        error = (f"Ожидается 2D {format_name} тензор dtype {dtype}, получены "
                 f"форма {tuple(packed.shape)} и dtype {packed.dtype}")
        logger.error(error)
        raise ValueError(error)
    if k <= 0:
        error = f"Логический K должен быть положительным, получен {k}"
        logger.error(error)
        raise ValueError(error)
    expected_units = ceil(k / items_per_unit)
    if packed.shape[1] != expected_units:
        error = (f"packed {format_name} {tuple(packed.shape)} не соответствует "
                 f"логическому K={k}: ожидалось {expected_units} элементов в строке")
        logger.error(error)
        raise ValueError(error)
    if packed.numel() == 0:
        error = "Пустой packed-тензор"
        logger.error(error)
        raise ValueError(error)
    return int(packed.shape[0])


def _pad_nibbles(q: torch.Tensor, items_per_unit: int) -> torch.Tensor:
    """Q -> беззнаковые nibble'ы int64, дополненные нулями до кратности items_per_unit."""
    nibbles = q.to(torch.int64) & NIBBLE_MASK
    k = nibbles.shape[1]
    pad = items_per_unit * ceil(k / items_per_unit) - k
    if pad:
        nibbles = torch.nn.functional.pad(nibbles, (0, pad))
    return nibbles


def _sign_extend(nibbles: torch.Tensor, k: int) -> torch.Tensor:
    """Nibble'ы [0, 15] -> signed int4 в int8, обрезка padding до логического K."""
    signed = torch.where(nibbles < 8, nibbles, nibbles - 16)
    return signed.to(torch.int8)[:, :k]


def _pack_units(q: torch.Tensor, items_per_unit: int) -> torch.Tensor:
    """Q -> целые packed-элементы в int64 (без финального cast к dtype формата)."""
    nibbles = _pad_nibbles(q, items_per_unit)
    units = nibbles.unflatten(-1, (-1, items_per_unit))
    shifts = torch.arange(items_per_unit, dtype=torch.int64) * 4
    return (units << shifts).sum(dim=-1)


def pack_int8(q: torch.Tensor) -> torch.Tensor:
    """Упаковывает Q [N, K] в int8 [N, ceil(K/2)]: два INT4 на байт."""
    validate_int4(q)
    return _pack_units(q, INT8_ITEMS_PER_UNIT).to(torch.uint8).view(torch.int8)


def unpack_int8(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Распаковывает int8 [N, ceil(K/2)] в Q [N, K] со sign extension."""
    validate_packed(packed, k, items_per_unit=INT8_ITEMS_PER_UNIT,
                    dtype=torch.int8, format_name="int8")
    units = packed.to(torch.uint8).to(torch.int64)
    lo = units & NIBBLE_MASK
    hi = (units >> 4) & NIBBLE_MASK
    nibbles = torch.stack((lo, hi), dim=-1).flatten(1)
    return _sign_extend(nibbles, k)


def pack_int32(q: torch.Tensor) -> torch.Tensor:
    """Упаковывает Q [N, K] в int32 [N, ceil(K/8)]: восемь INT4 на слово."""
    validate_int4(q)
    return _pack_units(q, INT32_ITEMS_PER_UNIT).to(torch.int32)


def unpack_int32(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Распаковывает int32 [N, ceil(K/8)] в Q [N, K] со sign extension."""
    validate_packed(packed, k, items_per_unit=INT32_ITEMS_PER_UNIT,
                    dtype=torch.int32, format_name="int32")
    words = packed.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(INT32_ITEMS_PER_UNIT, dtype=torch.int64) * 4
    nibbles = (words.unsqueeze(-1) >> shifts) & NIBBLE_MASK
    return _sign_extend(nibbles.flatten(1), k)
