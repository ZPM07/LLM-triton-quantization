"""CPU-тесты host-валидации API int4_gemm (этап 3).

Все логические проверки исполняются до запуска кернела и до обращений к
device, поэтому выполняются без GPU. Отбраковка некорректных форм, dtype и
параметров тайлинга до launch исключает тихую порчу результата и OOB-чтения.
"""

import pytest
import torch

from int4_llm.kernels.int4_gemm import int4_gemm, int4_gemm_reference
from int4_llm.quantization.pack import pack_int8, unpack_int8
from int4_llm.quantization.reference import quantize_weight_reference

N, K = 16, 128


def _cpu_inputs():
    """Логически корректные CPU-тензоры: (x [4,K] bf16, packed [N,K/2], scales)."""
    x = torch.zeros(4, K, dtype=torch.bfloat16)
    packed = torch.zeros(N, K // 2, dtype=torch.int8)
    scales = torch.ones(N, 1, dtype=torch.float16)
    return x, packed, scales


def test_valid_cpu_inputs_rejected_only_by_device():
    x, packed, scales = _cpu_inputs()
    with pytest.raises(ValueError, match="CUDA"):
        int4_gemm(x, packed, scales, N, K)


def test_rejects_x_with_wrong_k():
    x, packed, scales = _cpu_inputs()
    with pytest.raises(ValueError, match=r"x формы"):
        int4_gemm(x[:, : K - 8], packed, scales, N, K)
    with pytest.raises(ValueError):
        int4_gemm_reference(x[:, : K - 8], packed, scales, N, K)


def test_rejects_x_with_wrong_dtype():
    x, packed, scales = _cpu_inputs()
    with pytest.raises(ValueError, match="BF16"):
        int4_gemm(x.to(torch.float32), packed, scales, N, K)


def test_rejects_nonpositive_group_size():
    x, packed, scales = _cpu_inputs()
    with pytest.raises(ValueError):
        int4_gemm(x, packed, scales, N, K, group_size=0)
    with pytest.raises(ValueError):
        int4_gemm_reference(x, packed, scales, N, K, group_size=-1)


@pytest.mark.parametrize("block_k", [0, 96, 48])
def test_rejects_block_k_not_power_of_two(block_k: int):
    x, packed, scales = _cpu_inputs()
    with pytest.raises(ValueError, match="степень"):
        int4_gemm(x, packed, scales, N, K, block_k=block_k)


def test_rejects_block_k_not_dividing_group():
    """block_k степень двойки, но group_size на него не делится."""
    x, packed, scales = _cpu_inputs()
    with pytest.raises(ValueError, match="делить"):
        int4_gemm(x, packed, scales, N, K, group_size=48, block_k=32)


@pytest.mark.parametrize("name,bad", [("block_m", 8), ("block_n", 48),
                                      ("block_m", 0), ("block_k", 48)])
def test_rejects_non_power_of_two_tiles(name: str, bad: int):
    x, packed, scales = _cpu_inputs()
    with pytest.raises(ValueError, match="степень"):
        int4_gemm(x, packed, scales, N, K, **{name: bad})


def test_rejects_packed_row_mismatch():
    x, packed, scales = _cpu_inputs()
    with pytest.raises(ValueError, match="строк"):
        int4_gemm(x, packed[:-1], scales, N, K)


def test_rejects_wrong_packed_dtype():
    x, packed, scales = _cpu_inputs()
    with pytest.raises(ValueError, match="int8 или int32"):
        int4_gemm(x, packed.to(torch.int16), scales, N, K)


@pytest.mark.parametrize("scales", [
    torch.ones(N, 2, dtype=torch.float16),   # слишком много групп для K=128
    torch.ones(N, N, dtype=torch.float32).t()[: N - 1],  # меньше строк, чем N
    torch.ones(N, 1, dtype=torch.int16),     # не плавающий тип
])
def test_rejects_bad_scales(scales: torch.Tensor):
    x, packed, _ = _cpu_inputs()
    with pytest.raises(ValueError):
        int4_gemm(x, packed, scales, N, K)


@pytest.mark.parametrize("bias", [
    torch.zeros(N + 1, dtype=torch.bfloat16),               # лишний элемент
    torch.zeros(2, N, dtype=torch.bfloat16),                # не 1-D
    torch.zeros(N, dtype=torch.float32),                    # dtype != output
])
def test_rejects_bad_bias(bias: torch.Tensor):
    x, packed, scales = _cpu_inputs()
    with pytest.raises(ValueError, match="bias"):
        int4_gemm(x, packed, scales, N, K, bias=bias)


def test_rejects_noncontiguous_bias():
    x, packed, scales = _cpu_inputs()
    with pytest.raises(ValueError, match="bias"):
        int4_gemm(x, packed, scales, N, K,
                  bias=torch.zeros(2 * N, dtype=torch.bfloat16)[::2])


def test_reference_matches_formula_on_cpu():
    """Reference GEMM на CPU совпадает с ручной формулой без GEMM-аппарата."""
    n, k, m, group = 6, 192, 5, 64
    torch.manual_seed(3)
    weight = torch.randn(n, k)
    quantized = quantize_weight_reference(weight, group_size=group)
    packed = pack_int8(quantized.q)
    x = torch.randn(m, k, dtype=torch.bfloat16)

    actual = int4_gemm_reference(x, packed, quantized.scales, n, k,
                                 group_size=group)
    w_deq = (quantized.scales.to(torch.float32)
             .repeat_interleave(group, dim=1)
             * unpack_int8(packed, k).to(torch.float32)).to(torch.bfloat16)
    expected = (x.to(torch.float32) @ w_deq.to(torch.float32).T).to(torch.bfloat16)

    assert actual.shape == (m, n)
    assert torch.equal(actual, expected)
