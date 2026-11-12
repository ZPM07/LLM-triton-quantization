"""Тесты этапа 3: Triton INT4 GEMM с fused распаковкой.

GPU (маркер gpu): сверка с PyTorch reference (unpack -> dequantize ->
X @ W.T) на реальных формах слоёв Llama и граничных формах, M=128/512/2048,
BLOCK_K внутри группы scale, tail-маски M/N/K, знаковое расширение,
нулевые группы, оба packed-формата.
"""

import pytest
import torch

from int4_llm.kernels.int4_gemm import (int4_gemm, int4_gemm_fp32_diagnostic,
                                    int4_gemm_reference)
from int4_llm.kernels.pack import pack_int32_triton, pack_int8_triton
from int4_llm.quantization.pack import unpack_int8
from int4_llm.quantization.reference import quantize_weight_reference

pytestmark = pytest.mark.gpu

DEVICE = "cuda"
GROUP_SIZE = 128
# Исходная точка ТЗ для BF16 output; фактические ошибки замеряются отдельно.
RTOL = 2e-2
ATOL = 2e-2


def _make_case(N: int, K: int, seed: int = 0):
    """Квантованный случайный вес [N,K]: (scales, packed INT8, packed INT32)."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    weight = torch.randn(N, K, generator=generator, device=DEVICE, dtype=torch.float32)
    quantized = quantize_weight_reference(weight, group_size=GROUP_SIZE)
    return quantized.scales, pack_int8_triton(quantized.q), pack_int32_triton(quantized.q)


def _make_x(M: int, K: int, seed: int = 1):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    return torch.randn(M, K, generator=generator, device=DEVICE, dtype=torch.bfloat16)


# Реальные формы весов Llama-3.2-1B и синтетические: K/N кратные и не кратные
# tile и group size, K меньше группы, K не кратно 128.
SHAPES = [
    (1, 128),
    (64, 128),
    (96, 384),
    (128, 320),
    (48, 96),
    (64, 64),
    (33, 130),
]
LLAMA_SHAPES = [(2048, 2048), (512, 2048), (8192, 2048), (2048, 8192)]


@pytest.mark.parametrize("dtype", [torch.int8, torch.int32])
@pytest.mark.parametrize("M", [128, 512, 2048])
def test_matches_reference_required_M(M: int, dtype):
    N, K = 128, 384
    scales, packed8, packed32 = _make_case(N, K)
    packed = packed8 if dtype is torch.int8 else packed32
    x = _make_x(M, K)

    reference = int4_gemm_reference(x, packed8, scales, N, K)
    actual = int4_gemm(x, packed, scales, N, K)

    assert actual.shape == (M, N)
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("N,K", SHAPES)
@pytest.mark.parametrize("dtype", [torch.int8, torch.int32])
def test_matches_reference_edge_shapes(N: int, K: int, dtype):
    M = 128
    scales, packed8, packed32 = _make_case(N, K)
    packed = packed8 if dtype is torch.int8 else packed32
    x = _make_x(M, K)

    reference = int4_gemm_reference(x, packed8, scales, N, K)
    actual = int4_gemm(x, packed, scales, N, K)

    assert actual.shape == (M, N)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("N,K", LLAMA_SHAPES)
def test_matches_reference_llama_shapes(N: int, K: int):
    M = 2048
    scales, packed8, _ = _make_case(N, K)
    x = _make_x(M, K)

    reference = int4_gemm_reference(x, packed8, scales, N, K)
    actual = int4_gemm(x, packed8, scales, N, K)

    assert actual.shape == (M, N)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("block_k", [32, 64, 128])
def test_block_k_within_group(block_k: int):
    """BLOCK_K меньше/равен group_size: scale обязан браться из своей группы K."""
    N, K, M = 64, 384, 128
    scales, packed8, _ = _make_case(N, K)
    x = _make_x(M, K)

    reference = int4_gemm_reference(x, packed8, scales, N, K)
    actual = int4_gemm(x, packed8, scales, N, K, block_k=block_k)

    torch.testing.assert_close(actual, reference, rtol=RTOL, atol=ATOL)


def test_block_m_n_tail_masks():
    """M и N не кратны блокам: хвостовые строки/столбцы не должны читаться наугад."""
    N, K, M = 50, 256, 100
    scales, packed8, _ = _make_case(N, K)
    x = _make_x(M, K)

    reference = int4_gemm_reference(x, packed8, scales, N, K)
    actual = int4_gemm(x, packed8, scales, N, K, block_m=32, block_n=32)

    assert actual.shape == (M, N)
    torch.testing.assert_close(actual, reference, rtol=RTOL, atol=ATOL)


def test_int8_and_int32_agree():
    N, K, M = 64, 256, 128
    scales, packed8, packed32 = _make_case(N, K)
    x = _make_x(M, K)

    out8 = int4_gemm(x, packed8, scales, N, K)
    out32 = int4_gemm(x, packed32, scales, N, K)

    torch.testing.assert_close(out8, out32, rtol=RTOL, atol=ATOL)


def test_zero_groups_no_nan():
    """Нулевые группы (scale=0) не дают NaN/Inf и обнуляют вклад."""
    N, K, M = 64, 256, 128
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    weight = torch.randn(N, K, generator=generator, device=DEVICE, dtype=torch.float32)
    weight[:, :GROUP_SIZE] = 0.0
    quantized = quantize_weight_reference(weight, group_size=GROUP_SIZE)
    scales = quantized.scales.clone()
    scales[:, 0] = 0.0  # reference пишет scale=1 в пустую группу; нулевой scale проверяем явно
    assert (quantized.q[:, :GROUP_SIZE] == 0).all()
    packed = pack_int8_triton(quantized.q)
    x = _make_x(M, K)

    actual = int4_gemm(x, packed, scales, N, K)
    reference = int4_gemm_reference(x, packed, scales, N, K)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, rtol=RTOL, atol=ATOL)


def test_extreme_int4_values():
    """Веса только -8 и +7 — проверка знакового расширения в кернеле GEMM."""
    N, K, M = 32, 128, 16
    q = torch.full((N, K), -8, dtype=torch.int8, device=DEVICE)
    q[N // 2 :] = 7
    scales = torch.full((N, 1), 0.01, dtype=torch.float16, device=DEVICE)
    packed = pack_int8_triton(q)
    x = _make_x(M, K)

    actual = int4_gemm(x, packed, scales, N, K)
    reference = int4_gemm_reference(x, packed, scales, N, K)

    torch.testing.assert_close(actual, reference, rtol=RTOL, atol=ATOL)
    assert torch.isfinite(actual).all()


def test_zero_m_returns_empty_without_launch():
    """M=0 — законный пустой выход [0, N], без launch с gridDim=0."""
    N, K = 64, 128
    scales, packed8, _ = _make_case(N, K)
    x = torch.empty(0, K, device=DEVICE, dtype=torch.bfloat16)

    actual = int4_gemm(x, packed8, scales, N, K)

    assert actual.shape == (0, N)
    assert actual.dtype == torch.bfloat16


def test_reference_bf16_operand_semantics():
    """Исходные веса FP32, но операнды обоих путей — веса, округлённые до BF16.

    one-hot x превращает выход в одну колонку весов: reference и кернел
    обязаны побитово равняться bf16(q*scale); FP32-вес без BF16-округления
    выходит за допуск — тест различает семантику операндов.
    """
    n, k, col = 16, 128, 7
    generator = torch.Generator(device=DEVICE).manual_seed(11)
    weight = torch.randn(n, k, generator=generator, device=DEVICE) * 2000.0
    quantized = quantize_weight_reference(weight, group_size=GROUP_SIZE)
    packed = pack_int8_triton(quantized.q)
    x = torch.zeros(1, k, device=DEVICE, dtype=torch.bfloat16)
    x[0, col] = 1.0

    actual = int4_gemm(x, packed, quantized.scales, n, k)
    reference = int4_gemm_reference(x, packed, quantized.scales, n, k)
    w_fp32 = (unpack_int8(packed, k).to(torch.float32)
              * quantized.scales.to(torch.float32)[:, 0:1])
    expected_rounded = w_fp32.to(torch.bfloat16).to(torch.float32)[None, :, col]

    torch.testing.assert_close(actual.to(torch.float32), expected_rounded,
                               rtol=0, atol=0)
    torch.testing.assert_close(reference.to(torch.float32), expected_rounded,
                               rtol=0, atol=0)
    # FP32-вес без BF16-округления расходится сильнее допуска:
    # совпасть с reference случайно такой путь не может.
    assert (reference.to(torch.float32).flatten()
            - w_fp32[:, col]).abs().max().item() > ATOL


def test_fp32_diagnostic_reference():
    """FP32-diagnostic считает квантизованные веса без BF16-округления."""
    n, k, m = 16, 256, 8
    scales, packed8, _ = _make_case(n, k)
    x = _make_x(m, k)

    diagnostic = int4_gemm_fp32_diagnostic(x, packed8, scales, n, k)
    w_fp32 = (scales.to(torch.float32).repeat_interleave(GROUP_SIZE, dim=1)
              * unpack_int8(packed8, k).to(torch.float32))

    assert diagnostic.dtype == torch.float32
    assert torch.equal(diagnostic, x.to(torch.float32) @ w_fp32.T)


def test_bias_epilogue_matches_linear_semantics():
    """C bias кернел даёт round_bf16(FP32-аккумуляция + bias) — семантика F.linear."""
    n, k, m = 96, 256, 32
    scales, packed8, _ = _make_case(n, k)
    x = _make_x(m, k)
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    bias = torch.randn(n, generator=generator, device=DEVICE,
                       dtype=torch.bfloat16)

    actual = int4_gemm(x, packed8, scales, n, k, bias=bias)
    weight_bf16 = (unpack_int8(packed8, k).to(torch.float32)
                   * scales.to(torch.float32).repeat_interleave(GROUP_SIZE,
                                                                dim=1)
                   ).to(torch.bfloat16)
    expected = (x.to(torch.float32) @ weight_bf16.to(torch.float32).T
                + bias.to(torch.float32)).to(torch.bfloat16)

    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.to(torch.float32),
                               expected.to(torch.float32),
                               rtol=RTOL, atol=ATOL)
    # Без bias тот же вызов обязан расходиться сильнее допуска:
    # тест действительно проверяет прибавление bias, а не совпадает с ним.
    without = int4_gemm(x, packed8, scales, n, k)
    assert (without.to(torch.float32) - actual.to(torch.float32)).abs().max(
    ).item() > ATOL


def test_zero_bias_is_bitwise_noop():
    """FP32-сложение с нулём точно: bias=0 побитово равен вызову без bias."""
    n, k, m = 64, 128, 16
    scales, packed8, _ = _make_case(n, k)
    x = _make_x(m, k)
    bias = torch.zeros(n, device=DEVICE, dtype=torch.bfloat16)

    assert torch.equal(int4_gemm(x, packed8, scales, n, k, bias=bias),
                       int4_gemm(x, packed8, scales, n, k))


def test_invalid_block_k_rejected():
    scales, packed8, _ = _make_case(64, 128)
    x = _make_x(128, 128)

    with pytest.raises(ValueError):
        int4_gemm(x, packed8, scales, 64, 128, block_k=96)


def test_reference_parity_oracle_math():
    """Reference GEMM совпадает с прямой формулой X @ bf16(q*scales).T в FP32."""
    N, K, M = 48, 256, 32
    scales, packed8, _ = _make_case(N, K)
    x = _make_x(M, K)

    actual = int4_gemm_reference(x, packed8, scales, N, K)
    w_deq = (scales.to(torch.float32).repeat_interleave(GROUP_SIZE, dim=1)
             * unpack_int8(packed8, K).to(torch.float32)).to(torch.bfloat16)
    expected = x.to(torch.float32) @ w_deq.to(torch.float32).T

    # Разница — только BF16-округление выхода reference.
    torch.testing.assert_close(actual.to(torch.float32), expected, rtol=1e-2, atol=1e-2)
