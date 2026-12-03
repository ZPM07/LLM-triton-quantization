"""GPU-тесты Triton-кернела квантизации: побитовый паритет с reference.

Контракт кернела — ТЗ (исходный пункт 1): квантизация 2D-матрицы fp16→int4
собственным кернелом; численный договор — формула reference (ТЗ §2):
FP32-вычисления, ``scale = amax/7`` (``amax = 0`` → 1), RNE-округление,
``clip(-8, 7)``. Паритет побитовый по ``q`` и ``scales``: веса, checkpoint и
замеры этапов 5–6 обязаны не измениться после переключения CUDA-пути на
кернел.
"""

import pytest
import torch
from torch import nn

from int4_llm.kernels.quantize import quantize_weight_triton
from int4_llm.layers import quant_linear as quant_linear_module
from int4_llm.layers.quant_linear import QuantLinear
from int4_llm.quantization.reference import quantize_weight_reference

pytestmark = pytest.mark.gpu
DEVICE = "cuda"


def _assert_bitwise_parity(weight, group_size):
    kernel_q, kernel_scales = quantize_weight_triton(weight.to(DEVICE),
                                                     group_size=group_size)
    reference = quantize_weight_reference(weight.to(DEVICE),
                                          group_size=group_size)
    assert torch.equal(kernel_q, reference.q.to(DEVICE))
    assert torch.equal(kernel_scales, reference.scales.to(DEVICE))
    cpu_reference = quantize_weight_reference(weight, group_size=group_size)
    assert torch.equal(kernel_q.cpu(), cpu_reference.q)
    assert torch.equal(kernel_scales.cpu(), cpu_reference.scales)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n,k", [(1, 1), (2, 64), (5, 300), (33, 128), (8, 256)])
def test_matches_reference_bitwise_on_random(n, k, dtype):
    generator = torch.Generator().manual_seed(42 + n * k)
    weight = torch.randn(n, k, generator=generator).to(dtype) * 0.05
    _assert_bitwise_parity(weight, group_size=128)


@pytest.mark.parametrize("group_size", [64, 96])
def test_matches_reference_bitwise_custom_group_size(group_size):
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(16, 300, generator=generator) * 0.3
    _assert_bitwise_parity(weight, group_size=group_size)


def test_rne_ties_on_exact_dyadic_grid():
    """Значения ровно на .5*scale: округление round-half-to-even, как torch.round."""
    half_steps = torch.tensor([i * 0.125 for i in range(-14, 15)])
    row = half_steps.repeat(8)[:128]
    weight = row.unsqueeze(0).repeat(3, 1).to(torch.float16)
    _assert_bitwise_parity(weight, group_size=128)
    _, kernel_scales = quantize_weight_triton(weight.to(DEVICE))
    assert torch.all(kernel_scales == 0.25)


def test_zero_and_mixed_groups():
    weight = torch.zeros(6, 300, dtype=torch.float16)
    weight[1] = torch.randn(300, generator=torch.Generator().manual_seed(1)) * 0.2
    weight[2, :128] = 0.5
    weight[3] = torch.full((300,), 1e-6, dtype=torch.float16)
    weight[4, 200:] = -0.25
    _assert_bitwise_parity(weight, group_size=128)


def test_outliers_do_not_break_parity():
    weight = torch.randn(8, 256, generator=torch.Generator().manual_seed(3))
    weight[2, 17] = 8000.0
    weight[5, 200] = -3.5
    _assert_bitwise_parity(weight * 1e3, group_size=128)


def test_real_layer_shape_parity():
    weight = (torch.randn(8192, 2048, generator=torch.Generator().manual_seed(11))
              * 0.02).to(torch.float16)
    _assert_bitwise_parity(weight, group_size=128)


def test_non_contiguous_input_supported():
    weight = (torch.randn(64, 256, generator=torch.Generator().manual_seed(5))
              .t()).to(torch.float16)
    assert not weight.is_contiguous()
    assert not weight.to(DEVICE).is_contiguous()
    _assert_bitwise_parity(weight, group_size=128)


def test_rejects_non_2d_and_bad_group_size():
    with pytest.raises(ValueError):
        quantize_weight_triton(torch.zeros(4, 4, device=DEVICE).unsqueeze(0))
    with pytest.raises(ValueError):
        quantize_weight_triton(torch.zeros(4, 4, device=DEVICE), group_size=0)
    with pytest.raises(ValueError):
        quantize_weight_triton(torch.zeros(4, 4, dtype=torch.int8,
                                           device=DEVICE))


def test_custom_scale_dtype_parity():
    generator = torch.Generator().manual_seed(21)
    weight = (torch.randn(8, 300, generator=generator) * 0.05).to(torch.float16)
    kernel_q, kernel_scales = quantize_weight_triton(
        weight.to(DEVICE), scale_dtype=torch.float32)
    reference = quantize_weight_reference(weight.to(DEVICE),
                                          scale_dtype=torch.float32)
    assert torch.equal(kernel_q, reference.q.to(DEVICE))
    assert torch.equal(kernel_scales, reference.scales.to(DEVICE))


def test_rejects_cpu_input():
    with pytest.raises(ValueError):
        quantize_weight_triton(torch.zeros(4, 4))


def test_from_linear_cuda_calls_kernel(monkeypatch):
    """CUDA-путь from_linear обязан квантовать кернелом, а не тихо падать в reference."""
    calls = []
    real_kernel = quantize_weight_triton

    def spy(*args, **kwargs):
        calls.append(1)
        return real_kernel(*args, **kwargs)

    monkeypatch.setattr(quant_linear_module, "quantize_weight_triton", spy)
    weight = (torch.randn(128, 256, generator=torch.Generator().manual_seed(9))
              * 0.05).to(torch.bfloat16).to(DEVICE)
    layer = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16, device=DEVICE)
    with torch.no_grad():
        layer.weight.copy_(weight)
    QuantLinear.from_linear(layer, group_size=128)
    assert calls, "CUDA-путь from_linear не вызвал Triton-кернел квантизации"


def test_from_linear_cuda_matches_cpu_bitwise():
    weight = (torch.randn(96, 192, generator=torch.Generator().manual_seed(13))
              * 0.05).to(torch.bfloat16)
    layer_cpu = nn.Linear(192, 96, bias=True, dtype=torch.bfloat16)
    with torch.no_grad():
        layer_cpu.weight.copy_(weight)
        layer_cpu.bias.copy_(torch.randn(96) * 0.1)
    layer_cuda = nn.Linear(192, 96, bias=True, dtype=torch.bfloat16,
                           device=DEVICE)
    with torch.no_grad():
        layer_cuda.weight.copy_(weight.to(DEVICE))
        layer_cuda.bias.copy_(layer_cpu.bias.to(DEVICE))

    quant_cuda = QuantLinear.from_linear(layer_cuda, group_size=128)
    quant_cpu = QuantLinear.from_linear(layer_cpu, group_size=128)
    assert torch.equal(quant_cuda.packed_weight.cpu(), quant_cpu.packed_weight)
    assert torch.equal(quant_cuda.scales.cpu(), quant_cpu.scales)
