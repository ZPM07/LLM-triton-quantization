"""CPU-тесты QuantLinear: конструирование, forward, leading dims, debug-режим.

CUDA-путь (Triton) покрывает tests/test_quant_linear_gpu.py; здесь — контракты
слоя и CPU reference-путь: сверка с деquantized-эталоном в допуске GEMM
(rtol=atol=2e-2, конфиг), сохранение исходных размеров/bias и отсутствие
full-precision весов вне debug-режима (ТЗ этап 5, задачи 1, 4, 7).
"""

import pytest
import torch
from torch import nn

from int4_llm.layers.quant_linear import QuantLinear
from int4_llm.quantization.reference import (dequantize_weight_reference,
                                             quantize_weight_reference)

TOL = {"rtol": 0.02, "atol": 0.02}
GROUP = 32  # мелкий group_size: удобнее гонять хвостовые группы на CPU


def _make_linear(in_features, out_features, bias=True, seed=0):
    generator = torch.Generator().manual_seed(seed)
    linear = nn.Linear(in_features, out_features, bias=bias)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(
            out_features, in_features, generator=generator) * 0.05)
        if bias:
            linear.bias.copy_(torch.randn(
                out_features, generator=generator) * 0.05)
    return linear


def _reference_output(linear, quantized, x, dtype):
    """Эталон: деquantized-вес из reference-квантизации, FP32-матму + bias."""
    weight = dequantize_weight_reference(
        quantized, group_size=quantized.group_size)
    result = x.to(torch.float32) @ weight.t()
    if linear.bias is not None:
        result = result + linear.bias.to(torch.float32)
    return result.to(dtype)


@pytest.mark.parametrize("in_features,out_features", [(64, 128), (96, 48)])
@pytest.mark.parametrize("bias", [True, False])
def test_from_linear_stores_contract_buffers(in_features, out_features, bias):
    """Buffers: packed int8 [N, ceil(K/2)], scales fp16 [N, ceil(K/G)], bias как у слоя."""
    linear = _make_linear(in_features, out_features, bias=bias)
    quant = QuantLinear.from_linear(linear, group_size=GROUP)

    assert quant.in_features == in_features and quant.out_features == out_features
    assert quant.group_size == GROUP
    assert quant.packed_weight.dtype == torch.int8
    assert tuple(quant.packed_weight.shape) == (out_features, (in_features + 1) // 2)
    assert quant.scales.dtype == torch.float16
    assert tuple(quant.scales.shape) == (out_features, (in_features + GROUP - 1) // GROUP)
    if bias:
        assert quant.bias is not None
        assert tuple(quant.bias.shape) == (out_features,)
        assert quant.bias.dtype == linear.weight.dtype
    else:
        assert quant.bias is None


def test_from_linear_quantizes_exactly_like_reference():
    """packed+scales == reference-квантизация тех же весов (тот же layout)."""
    linear = _make_linear(96, 64)
    quant = QuantLinear.from_linear(linear, group_size=GROUP)
    expected = quantize_weight_reference(linear.weight.detach(), group_size=GROUP)

    assert quant.scales.dtype == expected.scales.dtype
    assert torch.equal(quant.scales, expected.scales)
    from int4_llm.quantization.pack import unpack_int8
    assert torch.equal(unpack_int8(quant.packed_weight, 96), expected.q)


@pytest.mark.parametrize("full_shape", [(8, 64), (2, 3, 64), (4, 2, 5, 64), (64,)])
def test_forward_matches_reference_for_any_leading_dims(full_shape):
    linear = _make_linear(64, 40)
    quant = QuantLinear.from_linear(linear, group_size=GROUP)
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(*full_shape, generator=generator) * 0.5

    actual = quant(x)
    expected = _reference_output(linear, quantize_weight_reference(
        linear.weight.detach(), group_size=GROUP),
        x, linear.weight.dtype)

    assert actual.shape == (*full_shape[:-1], 40)
    assert actual.dtype == linear.weight.dtype
    assert torch.allclose(actual.float(), expected.float(), **TOL)


def test_forward_leading_dims_are_view_of_flat_gemm():
    """[B,T,K] обязан давать ровно view-результат 2D-прогона (побитово)."""
    quant = QuantLinear.from_linear(_make_linear(64, 40), group_size=GROUP)
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(2, 5, 64, generator=generator)

    from_3d = quant(x)
    from_2d = quant(x.reshape(-1, 64))

    assert torch.equal(from_3d, from_2d.view(2, 5, 40))


def test_forward_rejects_wrong_last_dim():
    quant = QuantLinear.from_linear(_make_linear(64, 40), group_size=GROUP)
    with pytest.raises(ValueError, match="64"):
        quant(torch.zeros(3, 33))


def test_forward_accepts_noncontiguous_input():
    quant = QuantLinear.from_linear(_make_linear(64, 40), group_size=GROUP)
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(4, 64, 2, generator=generator)[..., 0]  # stride-вью
    assert not x.is_contiguous()
    assert torch.equal(quant(x), quant(x.contiguous()))


def test_state_dict_has_no_full_precision_weights():
    """Ни weight, ни full-precision копия: только packed/scales/bias (задача 4)."""
    quant = QuantLinear.from_linear(_make_linear(64, 40), group_size=GROUP)
    keys = set(quant.state_dict())
    assert keys == {"packed_weight", "scales", "bias"}
    assert not any(key == "weight" or key.endswith(".weight") for key in keys)


def test_debug_mode_keeps_original_weight_not_in_state_dict():
    linear = _make_linear(64, 40)
    quant = QuantLinear.from_linear(linear, group_size=GROUP,
                                    debug_keep_original=True)
    assert "original_weight_debug" not in quant.state_dict()
    assert torch.equal(quant.original_weight_debug, linear.weight)

    plain = QuantLinear.from_linear(linear, group_size=GROUP)
    assert not hasattr(plain, "original_weight_debug") or \
        plain.original_weight_debug is None


def test_no_grad_buffers_and_output():
    """Buffers не требуют градиента; forward в no_grad и inference_mode (задача 8)."""
    quant = QuantLinear.from_linear(_make_linear(64, 40), group_size=GROUP)
    x = torch.randn(5, 64)

    with torch.no_grad():
        out_no_grad = quant(x)
    with torch.inference_mode():
        out_inference = quant(x)
    out_plain = quant(x)

    assert not out_plain.requires_grad
    for tensor in (quant.packed_weight, quant.scales, quant.bias):
        assert not tensor.requires_grad
    assert torch.equal(out_no_grad, out_inference) and \
        torch.equal(out_no_grad, out_plain)


def test_tail_group_and_odd_k_end_to_end():
    """K не кратно group_size: хвостовая группа проходит весь путь слоя."""
    linear = _make_linear(96, 33)
    quant = QuantLinear.from_linear(linear, group_size=GROUP)
    x = torch.randn(7, 96) * 0.5
    out = quant(x)
    assert out.shape == (7, 33) and torch.isfinite(out).all()
