"""GPU-тесты QuantLinear: Triton-путь, сверка с эталоном, inference режимы.

Ключевой критерий этапа 5 — «QuantLinear совпадает с reference в пределах
зафиксированного допуска»: эталон — ``int4_gemm_reference`` (_unpack/dequant/
FP32-матму, та же семантика операндов, что у кернела) с bias-эпилогом до
округления; допуск rtol=atol=2e-2 (конфиг, этап 3).
"""

import copy

import pytest
import torch
from torch import nn

from int4_llm.kernels.int4_gemm import int4_gemm_reference
from int4_llm.layers.quant_linear import QuantLinear

pytestmark = pytest.mark.gpu
DEVICE = "cuda"
TOL = {"rtol": 0.02, "atol": 0.02}


def _cuda_linear(in_features, out_features, bias=True, seed=0):
    generator = torch.Generator().manual_seed(seed)
    weight = (torch.randn(out_features, in_features, generator=generator)
              * 0.05).to(torch.bfloat16).to(DEVICE)
    linear = nn.Linear(in_features, out_features, bias=bias, dtype=torch.bfloat16,
                       device=DEVICE)
    with torch.no_grad():
        linear.weight.copy_(weight)
        if bias:
            linear.bias.copy_(torch.randn(out_features, generator=generator)
                              .to(torch.bfloat16).to(DEVICE))
    return linear


def _oracle(quant: QuantLinear, x: torch.Tensor) -> torch.Tensor:
    """int4_gemm_reference + bias в FP32 до округления (семантика эпилога)."""
    result = int4_gemm_reference(
        x, quant.packed_weight, quant.scales, quant.out_features,
        quant.in_features, group_size=quant.group_size,
        output_dtype=torch.float32)
    if quant.bias is not None:
        result = result + quant.bias.to(torch.float32)
    return result.to(torch.bfloat16)


@pytest.mark.parametrize("in_features,out_features,group_size",
                         [(256, 128, 128), (192, 96, 128)])
@pytest.mark.parametrize("bias", [True, False])
def test_cuda_forward_matches_reference_within_tolerance(
        in_features, out_features, group_size, bias):
    linear = _cuda_linear(in_features, out_features, bias=bias)
    quant = QuantLinear.from_linear(linear, group_size=group_size)
    assert quant.packed_weight.is_cuda and quant.scales.is_cuda
    x = (torch.randn(37, in_features, generator=torch.Generator().manual_seed(5))
         * 0.5).to(torch.bfloat16).to(DEVICE)

    out = quant(x)

    assert out.device.type == "cuda"
    assert out.dtype == torch.bfloat16 and out.shape == (37, out_features)
    assert torch.allclose(out.float(), _oracle(quant, x).float(), **TOL)


def test_cuda_packing_matches_cpu_reference():
    """Triton-упаковка из CUDA from_linear == reference-упаковка CPU (layout §3.3)."""
    linear = _cuda_linear(256, 64)
    quant_cuda = QuantLinear.from_linear(linear, group_size=128)
    quant_cpu = QuantLinear.from_linear(linear.cpu(), group_size=128)

    assert torch.equal(quant_cuda.packed_weight.cpu(), quant_cpu.packed_weight)
    assert torch.equal(quant_cuda.scales.cpu(), quant_cpu.scales)
    if quant_cuda.bias is not None:
        assert torch.equal(quant_cuda.bias.cpu(), quant_cpu.bias)


def test_cuda_moving_cpu_layer_preserves_tensors_and_output():
    """Слой, построенный на CPU и переброшенный .to(cuda), считает то же самое."""
    linear = _cuda_linear(256, 128)
    layer_cpu = QuantLinear.from_linear(linear.cpu(), group_size=128)
    layer_gpu = copy.deepcopy(layer_cpu).to(DEVICE)  # .to() мутирует модуль on-place
    x = (torch.randn(9, 256, generator=torch.Generator().manual_seed(2))
         * 0.5).to(torch.bfloat16)

    out_cpu = layer_cpu(x)
    out_gpu = layer_gpu(x.to(DEVICE))

    assert out_gpu.device.type == "cuda"
    assert torch.allclose(out_gpu.cpu().float(), out_cpu.float(), **TOL)


def test_cuda_leading_dims_match_flat_view():
    quant = QuantLinear.from_linear(_cuda_linear(256, 128), group_size=128)
    x = (torch.randn(2, 6, 256, generator=torch.Generator().manual_seed(4))
         * 0.5).to(torch.bfloat16).to(DEVICE)

    assert torch.equal(quant(x), quant(x.reshape(-1, 256)).view(2, 6, 128))


def test_cuda_inference_modes_output_identical_and_gradless():
    quant = QuantLinear.from_linear(_cuda_linear(256, 128), group_size=128)
    x = (torch.randn(16, 256, generator=torch.Generator().manual_seed(6))
         * 0.5).to(torch.bfloat16).to(DEVICE)

    plain = quant(x)
    with torch.no_grad():
        no_grad_out = quant(x)
    with torch.inference_mode():
        inference_out = quant(x)

    assert not plain.requires_grad
    assert torch.equal(plain, no_grad_out) and torch.equal(plain, inference_out)


def test_cuda_llama_shapes_free_of_nan():
    """Формы k_proj (2048→512) и down_proj (8192→2048) без NaN/Inf."""
    for in_features, out_features in [(2048, 512), (8192, 2048)]:
        quant = QuantLinear.from_linear(
            _cuda_linear(in_features, out_features, seed=1), group_size=128)
        x = (torch.randn(128, in_features,
                         generator=torch.Generator().manual_seed(8))
             * 0.1).to(torch.bfloat16).to(DEVICE)
        out = quant(x)
        assert out.shape == (128, out_features)
        assert torch.isfinite(out).all()


def test_cuda_forward_actually_calls_triton_kernel(monkeypatch):
    """Wiring слой→кернел: CUDA-путь forward обязан вызвать int4_gemm ровно раз
    (иначе int4_gemm_reference тихо посчитает на GPU и тесты не заметят)."""
    import int4_llm.layers.quant_linear as quant_linear_module

    calls = []
    real_kernel = quant_linear_module.int4_gemm

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real_kernel(*args, **kwargs)

    monkeypatch.setattr(quant_linear_module, "int4_gemm", spy)
    quant = QuantLinear.from_linear(_cuda_linear(256, 128), group_size=128)
    x = (torch.randn(9, 256, generator=torch.Generator().manual_seed(15))
         * 0.5).to(torch.bfloat16).to(DEVICE)

    quant(x)

    assert len(calls) == 1


def test_cuda_forward_rejects_device_mismatch():
    """CPU-слой + CUDA-вход: явная ошибка, а не тихий расчёт не там."""
    layer_cpu = QuantLinear.from_linear(
        _cuda_linear(256, 128).cpu(), group_size=128)
    x_cuda = torch.zeros(4, 256, dtype=torch.bfloat16, device=DEVICE)

    with pytest.raises(ValueError, match="устройств"):
        layer_cpu(x_cuda)

