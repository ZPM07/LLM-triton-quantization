"""CPU-тесты примитивов benchmark-а этапа 4: метрики, схема, кандидаты, окружение.

Метрики — чистые функции (формулы ТЗ §этап 4), графики строятся из строк CSV
без GPU, разбор clock/power — на заготовленном выводе nvidia-smi.
"""

import statistics

import pytest

from int4_llm.evaluation.gemm_autotune import tiling_candidates
from int4_llm.evaluation.gemm_bench import (EXPERIMENT_FULL_OP_BIAS,
                                            EXPERIMENT_GEMM_ONLY,
                                            GEMM_BENCH_CSV_COLUMNS,
                                            METHOD_BF16_GEMM,
                                            METHOD_BF16_LINEAR_BIAS,
                                            METHOD_INT4_FUSED,
                                            METHOD_INT4_FUSED_BIAS,
                                            effective_tflops, rows_per_second,
                                            summarize_times)
from int4_llm.evaluation.plots import plot_latency_speedup


def test_csv_columns_unique_and_stable():
    assert len(GEMM_BENCH_CSV_COLUMNS) == len(set(GEMM_BENCH_CSV_COLUMNS))
    for required in ("median_ms", "p95_ms", "std_ms", "tflops", "rows_per_second",
                     "speedup_vs_bf16", "block_m", "num_stages",
                     "vram_peak_allocated_bytes", "compression_ratio"):
        assert required in GEMM_BENCH_CSV_COLUMNS


def test_effective_tflops_formula():
    """TFLOP/s = 2*M*N*K / время; 2*128*2048*2048 FLOP за 1 мс = 1.0737 TFLOP/s."""
    assert effective_tflops(128, 2048, 2048, median_ms=1.0) == pytest.approx(
        2 * 128 * 2048 * 2048 / 1e12 * 1000.0)
    assert effective_tflops(128, 2048, 2048, median_ms=0.5) == pytest.approx(
        2 * effective_tflops(128, 2048, 2048, median_ms=1.0))


def test_rows_per_second_formula():
    assert rows_per_second(128, median_ms=0.25) == pytest.approx(512_000.0)


def test_summarize_times_quartet():
    """Медиана/среднее по statistics; std с ddof=1; p95 — numpy-интерполяция."""
    median, mean, std, p95 = summarize_times([1.0, 2.0, 3.0, 4.0])
    assert median == 2.5 and mean == 2.5
    assert std == pytest.approx(statistics.stdev([1.0, 2.0, 3.0, 4.0]))
    assert p95 == pytest.approx(3.85)


def test_summarize_times_single_value():
    """Один замер: std ровно 0 (ddof не определён), все квантили равны ему."""
    assert summarize_times([0.5]) == (0.5, 0.5, 0.0, 0.5)


def test_tiling_candidates_respect_scale_constraint():
    """Каждый кандидат валиден для кернела и block_k делит group_size."""
    candidates = tiling_candidates(group_size=128)
    assert len(candidates) > 1
    seen = set()
    for tile in candidates:
        assert set(tile) == {"block_m", "block_n", "block_k", "num_warps",
                             "num_stages"}
        key = tuple(sorted(tile.items()))
        assert key not in seen
        seen.add(key)
        for name in ("block_m", "block_n", "block_k"):
            size = tile[name]
            assert size >= 16 and size & (size - 1) == 0, f"{name}={size}"
        assert 128 % tile["block_k"] == 0
        assert tile["num_warps"] >= 1 and tile["num_stages"] >= 1


def test_tiling_candidates_include_kernel_defaults():
    defaults = {"block_m": 64, "block_n": 64, "block_k": 64, "num_warps": 4,
                "num_stages": 4}
    assert defaults in tiling_candidates(group_size=128)


def test_collect_gpu_limits_info_parses_nvidia_smi(monkeypatch):
    from int4_llm.evaluation import environment

    class Completed:
        returncode = 0
        stdout = "1500 MHz, 2520 MHz, 80.00 W, 450.00 W, P8, 31\n"

    monkeypatch.setattr(environment.subprocess, "run",
                        lambda *a, **k: Completed())
    info = environment.collect_gpu_limits_info()
    assert info["clocks.sm"] == "1500 MHz"
    assert info["clocks.max.sm"] == "2520 MHz"
    assert info["power.limit"] == "80.00 W"
    assert info["power.default_limit"] == "450.00 W"
    assert info["pstate"] == "P8"


def test_collect_gpu_limits_info_degrades_on_failure(monkeypatch):
    """nvidia-smi недоступен — пустой dict, без падения benchmark-а."""
    from int4_llm.evaluation import environment

    def boom(*args, **kwargs):
        raise OSError("no nvidia-smi")

    monkeypatch.setattr(environment.subprocess, "run", boom)
    assert environment.collect_gpu_limits_info() == {}


def test_save_environment_snapshot_merges_extra_info(tmp_path, monkeypatch):
    """extra_info дописывается в снимок после базовой информации об окружении."""
    from int4_llm.evaluation import environment

    monkeypatch.setattr(environment, "collect_environment_info",
                        lambda include_triton_smoke=True: {"git_commit": "abc"})
    path = tmp_path / "environment_stage4.txt"

    environment.save_environment_snapshot(
        path, include_triton_smoke=False,
        extra_info={"gpu_pstate": "P8", "gpu_power.limit": "450.00 W"})

    text = path.read_text(encoding="utf-8")
    assert text.splitlines() == ["git_commit: abc", "gpu_pstate: P8",
                                 "gpu_power.limit: 450.00 W"]


def test_plot_latency_speedup_writes_pngs(tmp_path):
    rows = [{
        "experiment": EXPERIMENT_GEMM_ONLY, "method": METHOD_BF16_GEMM,
        "N": 2048, "K": 2048, "M": 128, "median_ms": 0.02,
        "speedup_vs_bf16": "1.0",
    }, {
        "experiment": EXPERIMENT_GEMM_ONLY, "method": METHOD_INT4_FUSED,
        "N": 2048, "K": 2048, "M": 128, "median_ms": 0.05,
        "speedup_vs_bf16": "0.4",
    }, {
        "experiment": EXPERIMENT_FULL_OP_BIAS, "method": METHOD_BF16_LINEAR_BIAS,
        "N": 512, "K": 2048, "M": 512, "median_ms": 0.01,
        "speedup_vs_bf16": "1.0",
    }, {
        "experiment": EXPERIMENT_FULL_OP_BIAS, "method": METHOD_INT4_FUSED_BIAS,
        "N": 512, "K": 2048, "M": 512, "median_ms": 0.02,
        "speedup_vs_bf16": "0.5",
    }]
    latency_path = tmp_path / "latency.png"
    speedup_path = tmp_path / "speedup.png"

    plot_latency_speedup(rows, latency_path, speedup_path)

    for path in (latency_path, speedup_path):
        assert path.exists() and path.stat().st_size > 0
        assert path.read_bytes().startswith(b"\x89PNG")


def test_plot_skips_pairs_without_speedup(tmp_path):
    """Пара без speedup (пустая строка CSV) пропускается, а не роняет график."""
    rows = [{
        "experiment": EXPERIMENT_GEMM_ONLY, "method": METHOD_BF16_GEMM,
        "N": 2048, "K": 2048, "M": 128, "median_ms": "0.02",
        "speedup_vs_bf16": "",
    }, {
        "experiment": EXPERIMENT_GEMM_ONLY, "method": METHOD_INT4_FUSED,
        "N": 2048, "K": 2048, "M": 128, "median_ms": "0.05",
        "speedup_vs_bf16": "",
    }]

    plot_latency_speedup(rows, tmp_path / "latency.png",
                         tmp_path / "speedup.png")

    assert (tmp_path / "speedup.png").exists()
