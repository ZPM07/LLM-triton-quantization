"""CPU-тесты PyTorch reference квантизации: формула, границы, dtype, метрики."""

import math

import pytest
import torch

from int4_llm.quantization.reference import (QuantizedWeightReference,
                                             compute_quantization_error,
                                             dequantize_weight_reference,
                                             quantize_weight_reference)

GROUP_SIZE = 128
QMIN = -8
QMAX = 7
SCALE_DTYPE = torch.float16

SHAPES = [(1, 1), (3, 5), (7, 127), (8, 128), (17, 129), (4, 256), (5, 300)]
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def groups_count(k: int, group_size: int = GROUP_SIZE) -> int:
    return math.ceil(k / group_size)


def quantize_random(n: int, k: int, dtype: torch.dtype) -> QuantizedWeightReference:
    torch.manual_seed(0)
    weight = torch.randn(n, k, dtype=dtype)
    return quantize_weight_reference(weight)


@pytest.mark.parametrize(("n", "k"), SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_quantize_shapes_dtypes_and_range(n, k, dtype):
    quantized = quantize_random(n, k, dtype)
    assert quantized.q.dtype == torch.int8
    assert quantized.q.shape == (n, k)
    assert quantized.q.min() >= QMIN and quantized.q.max() <= QMAX
    assert quantized.scales.dtype == SCALE_DTYPE
    assert quantized.scales.shape == (n, groups_count(k))
    assert quantized.original_shape == (n, k)
    assert quantized.original_dtype == dtype
    assert quantized.group_size == GROUP_SIZE


@pytest.mark.parametrize(("n", "k"), SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_dequantize_restores_shape_and_dtype(n, k, dtype):
    quantized = quantize_random(n, k, dtype)
    restored = dequantize_weight_reference(quantized)
    assert restored.shape == (n, k)
    assert restored.dtype == dtype
    assert torch.isfinite(restored.float()).all()


def test_round_half_to_even_exact():
    values = torch.tensor([[0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 7.0]])
    quantized = quantize_weight_reference(values)
    assert quantized.q[0].tolist() == [0, 2, 2, 4, 0, -2, -2, 7]


def test_zero_matrix_scale_one_and_q_zero():
    quantized = quantize_weight_reference(torch.zeros(3, 200))
    assert torch.equal(quantized.scales, torch.ones(3, groups_count(200),
                                                    dtype=SCALE_DTYPE))
    assert torch.equal(quantized.q, torch.zeros_like(quantized.q))
    restored = dequantize_weight_reference(quantized)
    assert torch.equal(restored, torch.zeros(3, 200))


def test_zero_group_inside_nonzero_matrix():
    weight = torch.full((2, GROUP_SIZE), 3.0)
    weight[1] = 0.0
    quantized = quantize_weight_reference(weight)
    assert torch.equal(quantized.scales[0], torch.full_like(quantized.scales[0], 3.0 / 7))
    assert torch.equal(quantized.scales[1], torch.ones_like(quantized.scales[1]))
    assert torch.equal(quantized.q[1], torch.zeros(GROUP_SIZE, dtype=torch.int8))


@pytest.mark.parametrize("constant", [3.5, -3.5])
def test_constant_matrix_roundtrip_exact(constant):
    weight = torch.full((2, 200), constant)
    quantized = quantize_weight_reference(weight)
    expected_q = 7 if constant > 0 else -7
    assert (quantized.q == expected_q).all()
    restored = dequantize_weight_reference(quantized)
    assert torch.equal(restored, weight)


def test_outlier_affects_only_own_group():
    weight = torch.full((1, 2 * GROUP_SIZE), 1e-2)
    weight[0, GROUP_SIZE // 2] = 1e3
    quantized = quantize_weight_reference(weight)
    assert torch.isclose(quantized.scales[0, 0].float(),
                         torch.tensor(1e3 / 7), rtol=2e-3)
    assert torch.isclose(quantized.scales[0, 1].float(),
                         torch.tensor(1e-2 / 7), rtol=2e-3)


def test_partial_group_amax_uses_real_elements():
    weight = torch.zeros(1, 129)
    weight[0, 128] = -7.0
    quantized = quantize_weight_reference(weight)
    assert quantized.q.shape == (1, 129)
    assert torch.equal(quantized.scales[0], torch.ones(2, dtype=SCALE_DTYPE))
    assert quantized.q[0, 128].item() == -7


def test_metadata_documents_formula_and_rounding():
    quantized = quantize_random(8, 129, torch.float32)
    meta = quantized.metadata
    assert meta["method"] == "symmetric_per_group"
    assert (meta["qmin"], meta["qmax"]) == (QMIN, QMAX)
    assert meta["rounding"] == "round_half_to_even"
    assert meta["scale_compute_dtype"] == "torch.float32"
    assert meta["scale_store_dtype"] == str(SCALE_DTYPE)
    assert meta["num_groups"] == groups_count(129)
    assert meta["padded_k"] == groups_count(129) * GROUP_SIZE


def test_dequantize_contract_signature_and_output_dtype():
    quantized = quantize_random(4, 300, torch.bfloat16)
    restored = dequantize_weight_reference(quantized.q, quantized.scales, (4, 300))
    assert restored.shape == (4, 300)
    assert restored.dtype == torch.float32
    restored_bf16 = dequantize_weight_reference(quantized.q, quantized.scales, (4, 300),
                                                output_dtype=torch.bfloat16)
    assert restored_bf16.dtype == torch.bfloat16


def test_dequantize_supports_full_int4_range():
    q = torch.tensor([[QMIN, -1, 0, QMAX]])
    scales = torch.full((1, 1), 2.0, dtype=SCALE_DTYPE)
    restored = dequantize_weight_reference(q, scales, (1, 4))
    assert torch.equal(restored, torch.tensor([[-16.0, -2.0, 0.0, 14.0]]))


@pytest.mark.parametrize("bad_weight", [
    torch.zeros(10),
    torch.zeros(2, 3, 4),
    torch.zeros(2, 4, dtype=torch.int32),
])
def test_quantize_rejects_bad_input(bad_weight):
    with pytest.raises(ValueError):
        quantize_weight_reference(bad_weight)


def test_quantize_rejects_bad_group_size():
    with pytest.raises(ValueError):
        quantize_weight_reference(torch.zeros(2, 4), group_size=0)


def test_compute_quantization_error_manual():
    weight = torch.tensor([1.0, 2.0, 3.0, 4.0])
    restored = torch.tensor([1.5, 2.0, 2.0, 5.0])
    metrics = compute_quantization_error(weight, restored)
    assert metrics.mae == pytest.approx(0.625)
    assert metrics.rmse == pytest.approx(0.75)
    assert metrics.max_abs_error == pytest.approx(1.0)


def test_compute_quantization_error_zero_and_finite():
    metrics_zero = compute_quantization_error(torch.zeros(8, 128), torch.zeros(8, 128))
    assert metrics_zero.mae == 0.0 and metrics_zero.max_abs_error == 0.0
    torch.manual_seed(1)
    weight = torch.randn(8, 128)
    restored = dequantize_weight_reference(quantize_weight_reference(weight))
    metrics = compute_quantization_error(weight, restored)
    for value in (metrics.mae, metrics.rmse, metrics.max_abs_error):
        assert math.isfinite(value) and value >= 0.0


@pytest.mark.gpu
def test_quantize_reference_cuda_matches_cpu_bitwise():
    """Квант reference побитово одинаков на CPU и CUDA (regression: деление на
    python-скаляр на CUDA — умножение на обратную величину, другие ulp)."""
    weight = (torch.randn(96, 320, generator=torch.Generator().manual_seed(13))
              * 0.05).to(torch.bfloat16)

    from_cpu = quantize_weight_reference(weight, group_size=128)
    from_cuda = quantize_weight_reference(weight.to("cuda"), group_size=128)

    assert torch.equal(from_cuda.q.cpu(), from_cpu.q)
    assert torch.equal(from_cuda.scales.cpu(), from_cpu.scales)
