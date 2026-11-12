"""Тесты этапа 2: упаковка INT4 в INT8/INT32.

CPU: PyTorch reference pack/unpack, точный nibble layout, padding, учёт
памяти. GPU (маркер gpu): Triton-кернелы дают побитово те же packed
байты/слова, что reference, roundtrip точный, валидация отбраковывает
некорректный вход.
"""

import math

import pytest
import torch

from int4_llm.evaluation.memory import packing_memory_stats
from int4_llm.kernels.pack import (pack_int32_triton, pack_int8_triton,
                                   unpack_int32_triton, unpack_int8_triton)
from int4_llm.quantization.pack import (pack_int32, pack_int8, unpack_int32,
                                        unpack_int8)
from int4_llm.quantization.reference import (dequantize_weight_reference,
                                             quantize_weight_reference)

# Формы из ТЗ §8.3 плюс границы 8/16/128 в чётном и нечётном варианте.
SHAPES = [(1, 1), (3, 5), (7, 127), (8, 128), (17, 129), (4, 256), (5, 300)]
BOUNDARY_SHAPES = [(2, k) for k in (1, 2, 3, 7, 8, 9, 15, 16, 17, 127, 128, 129)]
ALL_SHAPES = SHAPES + BOUNDARY_SHAPES

# (метка, pack, unpack, элементов в packed-единице)
PACKERS = [("int8", pack_int8, unpack_int8, 2),
           ("int32", pack_int32, unpack_int32, 8)]
TRITON_PACKERS = [("int8", pack_int8_triton, unpack_int8_triton, pack_int8,
                   unpack_int8, 2, torch.int8),
                  ("int32", pack_int32_triton, unpack_int32_triton, pack_int32,
                   unpack_int32, 8, torch.int32)]

# Все 16 значений signed INT4: two's complement nibble'ы 8,9,...,15,0,...,7.
ALL_VALUES = list(range(-8, 8))
# Граничные значения, обязательные по критерию приёмки этапа 2.
EDGE_VALUES = [-8, -7, -1, 0, 1, 7]


def make_q(n: int, k: int, device: str = "cpu") -> torch.Tensor:
    torch.manual_seed(k * 1000 + n)
    return torch.randint(-8, 8, (n, k), dtype=torch.int8, device=device)


def as_bytes(packed: torch.Tensor) -> torch.Tensor:
    return packed.view(torch.uint8)


def packed_int32_words(packed: torch.Tensor) -> list[int]:
    return [int(v) for v in packed.flatten().tolist()]


# ---------------------------------------------------------------------------
# Reference INT8: точный nibble layout (ТЗ §3.3)
# ---------------------------------------------------------------------------

def test_pack_int8_exact_nibble_layout():
    # [7, -8]: u = [7, 8] -> 0x87 (7 в младшем nibble); [1, 0]: u = [1, 0] -> 0x01.
    packed = pack_int8(torch.tensor([[7, -8], [1, 0]], dtype=torch.int8))
    assert packed.dtype == torch.int8
    assert packed.shape == (2, 1)
    assert as_bytes(packed).tolist() == [[0x87], [0x01]]


def test_pack_int8_all_values_exact_bytes():
    packed = pack_int8(torch.tensor([ALL_VALUES], dtype=torch.int8))
    expected = [0x98, 0xBA, 0xDC, 0xFE, 0x10, 0x32, 0x54, 0x76]
    assert as_bytes(packed).flatten().tolist() == expected


def test_pack_int8_odd_k_pads_high_nibble_with_zero():
    packed = pack_int8(torch.tensor([[7, -8, 1]], dtype=torch.int8))
    # Байт 0: u = [7, 8] -> 0x87; байт 1: u = [1, padding] -> 0x01.
    assert as_bytes(packed).flatten().tolist() == [0x87, 0x01]


# ---------------------------------------------------------------------------
# Reference INT32: точный nibble layout
# ---------------------------------------------------------------------------

def test_pack_int32_exact_word_layout():
    # u = [1..7, 8], элемент с меньшим индексом — младший nibble: 0x87654321.
    packed = pack_int32(torch.tensor([[1, 2, 3, 4, 5, 6, 7, -8]], dtype=torch.int8))
    assert packed.dtype == torch.int32
    assert packed.shape == (1, 1)
    # 0x87654321 как знаковое int32.
    assert packed_int32_words(packed) == [0x87654321 - 2**32]


def test_pack_int32_all_values_exact_words():
    packed = pack_int32(torch.tensor([ALL_VALUES], dtype=torch.int8))
    # Nibble'ы младшего слова: 8..F; старшего: 0..7.
    assert packed_int32_words(packed) == [0xFEDCBA98 - 2**32, 0x76543210]


def test_pack_int32_odd_k_pads_word_with_zero():
    packed = pack_int32(torch.tensor([[1, 2, 3, 4, 5, 6, 7, -8, 5]], dtype=torch.int8))
    words = packed_int32_words(packed)
    assert len(words) == 2
    assert words[1] & 0xFFFFFFF0 == 0  # padding-nibble'ы равны нулю
    assert words[1] & 0xF == 5


# ---------------------------------------------------------------------------
# Reference roundtrip: случайные, граничные и нулевые значения
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("label,pack,unpack,items_per_unit", PACKERS,
                         ids=[p[0] for p in PACKERS])
@pytest.mark.parametrize("shape", ALL_SHAPES)
def test_pack_roundtrip_random_exact(shape, label, pack, unpack, items_per_unit):
    n, k = shape
    q = make_q(n, k)
    packed = pack(q)
    assert packed.shape == (n, math.ceil(k / items_per_unit))
    assert torch.equal(unpack(packed, k), q)


@pytest.mark.parametrize("label,pack,unpack,items_per_unit", PACKERS,
                         ids=[p[0] for p in PACKERS])
@pytest.mark.parametrize("shape", ALL_SHAPES)
def test_pack_edge_values_survive_roundtrip(shape, label, pack, unpack,
                                            items_per_unit):
    n, k = shape
    q = torch.full((n, k), -8, dtype=torch.int8)
    q[:, ::2] = 7
    assert torch.equal(unpack(pack(q), k), q)


@pytest.mark.parametrize("label,pack,unpack,items_per_unit", PACKERS,
                         ids=[p[0] for p in PACKERS])
@pytest.mark.parametrize("shape", ALL_SHAPES)
def test_pack_roundtrip_zero_matrix(shape, label, pack, unpack, items_per_unit):
    n, k = shape
    q = torch.zeros(n, k, dtype=torch.int8)
    assert torch.equal(unpack(pack(q), k), q)


# ---------------------------------------------------------------------------
# Интеграция с reference-квантизацией этапа 1
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("label,pack,unpack,items_per_unit", PACKERS,
                         ids=[p[0] for p in PACKERS])
def test_packing_roundtrip_preserves_reference_quantization(label, pack, unpack,
                                                            items_per_unit):
    torch.manual_seed(7)
    ref = quantize_weight_reference(torch.randn(17, 129, dtype=torch.float32) * 3)
    packed = pack(ref.q)
    roundtripped = unpack(packed, ref.q.shape[1])
    assert torch.equal(roundtripped, ref.q)
    restored = dequantize_weight_reference(roundtripped, ref.scales,
                                           ref.original_shape)
    assert torch.equal(restored, dequantize_weight_reference(ref))


# ---------------------------------------------------------------------------
# Валидация входа
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    torch.zeros(4, dtype=torch.int8),                       # 1D
    torch.zeros(2, 4, dtype=torch.float32),                 # не int8
    torch.zeros(0, 4, dtype=torch.int8),                    # пустая
    torch.tensor([[8, 0], [0, 0]], dtype=torch.int8),       # > QMAX
    torch.tensor([[-9, 0], [0, 0]], dtype=torch.int8),      # < QMIN
])
def test_pack_rejects_invalid_q(bad):
    with pytest.raises(ValueError):
        pack_int8(bad)
    with pytest.raises(ValueError):
        pack_int32(bad)


def test_unpack_rejects_wrong_packed_length_for_k():
    packed = pack_int8(torch.tensor([[1, 2, 3, 4]], dtype=torch.int8))
    with pytest.raises(ValueError):
        unpack_int8(packed, 9)      # потребовалось бы 5 байт
    packed32 = pack_int32(torch.zeros(1, 16, dtype=torch.int8))
    with pytest.raises(ValueError):
        unpack_int32(packed32, 17)  # потребовалось бы 3 слова


@pytest.mark.parametrize("unpack,bad_packed,k", [
    (unpack_int8, torch.zeros(4, dtype=torch.int8), 8),        # 1D
    (unpack_int8, torch.zeros(2, 2, dtype=torch.uint8), 8),    # не int8
    (unpack_int8, torch.zeros(0, 2, dtype=torch.int8), 4),     # пустая
    (unpack_int32, torch.zeros(1, dtype=torch.int32), 8),      # 1D
    (unpack_int32, torch.zeros(2, 1, dtype=torch.int64), 8),   # не int32
    (unpack_int32, torch.zeros(0, 1, dtype=torch.int32), 4),   # пустая
])
def test_unpack_rejects_invalid_packed(unpack, bad_packed, k):
    with pytest.raises(ValueError):
        unpack(bad_packed, k)


# ---------------------------------------------------------------------------
# Учёт памяти (критерий: scales и padding учтены)
# ---------------------------------------------------------------------------

def test_memory_stats_minimal_with_padding():
    stats = packing_memory_stats(n=1, k=1)
    assert stats.original_bytes == 2
    assert stats.packed_int8_bytes == 1
    assert stats.packed_int32_bytes == 4
    assert stats.scale_bytes == 2
    assert stats.padding_bits_int8 == 4
    assert stats.padding_bits_int32 == 28
    assert stats.total_int8_bytes == 3
    assert stats.total_int32_bytes == 6
    assert math.isclose(stats.compression_ratio_int8, 2 / 3)
    assert math.isclose(stats.compression_ratio_int32, 2 / 6)


def test_memory_stats_even_k_no_padding():
    stats = packing_memory_stats(n=8, k=128)
    assert stats.padding_bits_int8 == 0
    assert stats.padding_bits_int32 == 0
    assert stats.original_bytes == 8 * 128 * 2
    assert stats.packed_int8_bytes == 512
    assert stats.packed_int32_bytes == 512
    assert stats.scale_bytes == 8 * 1 * 2
    assert stats.total_int8_bytes == 512 + 16


def test_memory_stats_llama_shape_is_below_theoretical_4x():
    # q_proj 2048x2048: 4x только для самих INT4, scales добавляют байтов.
    stats = packing_memory_stats(n=2048, k=2048)
    assert stats.original_bytes == 2048 * 2048 * 2
    assert stats.packed_int8_bytes == 2048 * 1024
    assert stats.scale_bytes == 2048 * 16 * 2
    assert stats.compression_ratio_int8 < 4.0
    assert math.isclose(stats.compression_ratio_int8,
                        (2048 * 2048 * 2) / (2048 * 1024 + 2048 * 16 * 2))


def test_memory_stats_odd_k_counts_padding_nibbles():
    stats = packing_memory_stats(n=3, k=5)
    assert stats.padding_bits_int8 == 3 * 1 * 4
    assert stats.padding_bits_int32 == 3 * 3 * 4
    assert stats.packed_int8_bytes == 3 * 3
    assert stats.packed_int32_bytes == 3 * 4


def test_memory_stats_rejects_degenerate_input():
    with pytest.raises(ValueError):
        packing_memory_stats(n=0, k=10)
    with pytest.raises(ValueError):
        packing_memory_stats(n=2, k=0)
    with pytest.raises(ValueError):
        packing_memory_stats(n=2, k=8, group_size=0)


# ---------------------------------------------------------------------------
# GPU: Triton-кернелы
# ---------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("label,triton_pack,triton_unpack,ref_pack,ref_unpack,"
                         "items_per_unit,out_dtype",
                         TRITON_PACKERS, ids=[p[0] for p in TRITON_PACKERS])
@pytest.mark.parametrize("shape", ALL_SHAPES)
def test_triton_pack_matches_reference_bitwise(shape, label, triton_pack,
                                               triton_unpack, ref_pack,
                                               ref_unpack, items_per_unit,
                                               out_dtype):
    q = make_q(*shape, device="cuda")
    packed = triton_pack(q)
    assert packed.is_cuda
    assert packed.dtype == out_dtype
    assert packed.shape == (shape[0], math.ceil(shape[1] / items_per_unit))
    assert torch.equal(packed.cpu(), ref_pack(q.cpu()))
    # Побитовую идентичность дополняет кросс-распаковка reference-кодом.
    assert torch.equal(ref_unpack(packed.cpu(), shape[1]), q.cpu())


@pytest.mark.gpu
@pytest.mark.parametrize("label,triton_pack,triton_unpack,ref_pack,ref_unpack,"
                         "items_per_unit,out_dtype",
                         TRITON_PACKERS, ids=[p[0] for p in TRITON_PACKERS])
@pytest.mark.parametrize("shape", ALL_SHAPES)
def test_triton_unpack_matches_q(shape, label, triton_pack, triton_unpack,
                                 ref_pack, ref_unpack, items_per_unit,
                                 out_dtype):
    n, k = shape
    q = make_q(n, k, device="cuda")
    packed = triton_pack(q)
    assert torch.equal(triton_unpack(packed, k), q)
    # Reference-упаковку Triton-распаковывает так же точно.
    assert torch.equal(triton_unpack(ref_pack(q.cpu()).cuda(), k), q)


@pytest.mark.gpu
def test_triton_exact_values_match_layout_contract():
    q = torch.tensor([ALL_VALUES + EDGE_VALUES], dtype=torch.int8, device="cuda")
    packed = pack_int8_triton(q)
    assert as_bytes(packed).flatten().tolist() == [0x98, 0xBA, 0xDC, 0xFE,
                                                   0x10, 0x32, 0x54, 0x76,
                                                   0x98, 0x0F, 0x71]


@pytest.mark.gpu
def test_triton_and_reference_interoperate_on_edge_values():
    q = torch.tensor([ALL_VALUES + EDGE_VALUES], dtype=torch.int8, device="cuda")
    k = q.shape[1]
    assert torch.equal(unpack_int8(pack_int8_triton(q).cpu(), k), q.cpu())
    assert torch.equal(unpack_int32(pack_int32_triton(q).cpu(), k), q.cpu())
    assert torch.equal(unpack_int8_triton(pack_int8(q.cpu()).cuda(), k), q)
    assert torch.equal(unpack_int32_triton(pack_int32(q.cpu()).cuda(), k), q)


@pytest.mark.gpu
def test_pack_triton_rejects_cpu_noncontiguous_and_invalid_q():
    cpu_q = torch.zeros(2, 4, dtype=torch.int8)
    noncontig = torch.zeros(2, 6, dtype=torch.int8, device="cuda")[:, :4]
    out_of_range = torch.tensor([[8]], dtype=torch.int8, device="cuda")
    for triton_pack in (pack_int8_triton, pack_int32_triton):
        with pytest.raises(ValueError):
            triton_pack(cpu_q)
        with pytest.raises(ValueError):
            triton_pack(noncontig)
        with pytest.raises(ValueError):
            triton_pack(out_of_range)


@pytest.mark.gpu
def test_unpack_int8_triton_rejects_cpu_noncontiguous_and_wrong_k():
    with pytest.raises(ValueError):
        unpack_int8_triton(torch.zeros(2, 2, dtype=torch.int8), 4)  # cpu
    noncontig = torch.zeros(2, 4, dtype=torch.int8, device="cuda")[:, :3]
    with pytest.raises(ValueError):
        unpack_int8_triton(noncontig, 5)  # stride строки != packed_k
    with pytest.raises(ValueError):
        unpack_int8_triton(torch.zeros(2, 2, dtype=torch.int8, device="cuda"), 9)


@pytest.mark.gpu
def test_unpack_int32_triton_rejects_cpu_noncontiguous_and_wrong_k():
    with pytest.raises(ValueError):
        unpack_int32_triton(torch.zeros(2, 1, dtype=torch.int32), 8)  # cpu
    noncontig = torch.zeros(2, 3, dtype=torch.int32, device="cuda")[:, :2]
    with pytest.raises(ValueError):
        unpack_int32_triton(noncontig, 16)  # stride строки != packed_k
    with pytest.raises(ValueError):
        unpack_int32_triton(torch.zeros(2, 1, dtype=torch.int32, device="cuda"), 17)


@pytest.mark.gpu
@pytest.mark.parametrize("label,triton_pack,triton_unpack,ref_pack,ref_unpack,"
                         "items_per_unit,out_dtype",
                         TRITON_PACKERS, ids=[p[0] for p in TRITON_PACKERS])
def test_triton_roundtrip_on_llama_layer_shape(label, triton_pack,
                                               triton_unpack, ref_pack,
                                               ref_unpack, items_per_unit,
                                               out_dtype):
    q = make_q(2048, 2048, device="cuda")
    packed = triton_pack(q)
    assert packed.shape == (2048, 2048 // items_per_unit)
    assert torch.equal(triton_unpack(packed, 2048), q)
