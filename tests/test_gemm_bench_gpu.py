"""GPU-тесты примитивов benchmark-а этапа 4: замерщик, общий кейс, autotune.

Замер latency обязан соответствовать правилам ТЗ: CUDA events, прогрев до
измерений, синхронизация, медиана/p95/std и сырые времена каждого повтора.
"""

import pytest
import torch

from int4_llm.evaluation.gemm_autotune import autotune_case, tiling_candidates
from int4_llm.evaluation.gemm_bench import (GEMM_BENCH_CSV_COLUMNS,
                                            LatencyStats, make_gemm_case,
                                            measure_latency)
from int4_llm.kernels.pack import pack_int8_triton
from int4_llm.quantization.reference import quantize_weight_reference

pytestmark = pytest.mark.gpu
DEVICE = "cuda"


def test_measure_latency_returns_full_stats_and_raw_times():
    x = torch.randn(64, 64, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.randn(64, 64, device=DEVICE, dtype=torch.bfloat16)

    stats = measure_latency(lambda: x @ weight.t(), warmup_iters=3,
                            measurement_iters=5)

    assert isinstance(stats, LatencyStats)
    assert len(stats.times_ms) == 5
    assert all(t > 0 for t in stats.times_ms)
    assert stats.median_ms > 0 and stats.p95_ms > 0
    assert stats.p95_ms >= stats.median_ms
    assert stats.std_ms >= 0
    assert stats.vram_peak_allocated_bytes > 0
    assert stats.vram_peak_reserved_bytes >= stats.vram_peak_allocated_bytes


def test_measure_latency_excludes_warmup_from_times():
    calls = []

    def counted():
        calls.append(1)

    stats = measure_latency(counted, warmup_iters=2, measurement_iters=3)
    assert len(calls) == 5
    assert len(stats.times_ms) == 3


def test_make_gemm_case_shares_one_weight_matrix():
    """BF16-вес и packed INT4-вес — из одной исходной матрицы (ТЗ §этап 4)."""
    n, k, m = 64, 256, 16
    case = make_gemm_case(n, k, m, device=DEVICE)

    assert case.weight.dtype == torch.bfloat16 and case.weight.shape == (n, k)
    assert case.x.dtype == torch.bfloat16 and case.x.shape == (m, k)
    assert case.bias.dtype == torch.bfloat16 and case.bias.shape == (n,)
    assert case.packed.dtype == torch.int8
    assert case.scales.shape == (n, 2)

    requantized = quantize_weight_reference(case.weight, group_size=128)
    assert torch.equal(case.packed, pack_int8_triton(requantized.q))
    assert torch.equal(case.scales, requantized.scales)


def test_make_gemm_case_deterministic_by_seed():
    a = make_gemm_case(32, 128, 8, seed=7, device=DEVICE)
    b = make_gemm_case(32, 128, 8, seed=7, device=DEVICE)
    assert torch.equal(a.weight, b.weight)
    assert torch.equal(a.x, b.x)
    assert torch.equal(a.bias, b.bias)


def test_autotune_case_picks_valid_tiling_and_keeps_all_rows():
    n, k, m = 64, 256, 16
    case = make_gemm_case(n, k, m, device=DEVICE)
    candidates = [t for t in tiling_candidates(128)
                  if t["block_m"] <= 32 and t["block_n"] <= 32][:3]
    assert len(candidates) >= 2

    result = autotune_case(case, candidates, warmup_iters=2, measurement_iters=4)

    assert set(result.best) == {"block_m", "block_n", "block_k", "num_warps",
                                "num_stages"}
    assert result.best in candidates
    assert len(result.rows) == len(candidates)
    for row in result.rows:
        assert row["status"] in ("ok", "skipped")
        if row["status"] == "ok":
            assert row["median_ms"] > 0
        else:
            assert row["median_ms"] is None
    ok_medians = [row["median_ms"] for row in result.rows if row["status"] == "ok"]
    best_median = next(r["median_ms"] for r in result.rows
                       if all(r[field] == result.best[field]
                              for field in result.best))
    assert best_median == min(ok_medians)


def test_autotune_case_skips_out_of_resources_rows():
    """Kernel с tile 128x128x128/8w не влезает в shared memory — строка skipped."""
    n, k, m = 64, 256, 16
    case = make_gemm_case(n, k, m, device=DEVICE)
    candidates = [{"block_m": 128, "block_n": 128, "block_k": 128,
                   "num_warps": 8, "num_stages": 4}]

    result = autotune_case(case, candidates, warmup_iters=1, measurement_iters=2)

    assert result.rows[0]["status"] == "skipped"
    assert result.best is None


def test_latency_stats_fields_match_csv_columns():
    """Поля LatencyStats (кроме сырых times_ms) — имена колонок схемы CSV."""
    for field in LatencyStats.__dataclass_fields__:
        if field != "times_ms":
            assert field in GEMM_BENCH_CSV_COLUMNS
