"""CPU-стражи артефактов benchmark-а (схема CSV, состав, самосогласованность).

Метрики считаются уже на записанных числах — тест ловит рассинхрон формул
или потерянные конфигурации до отчёта, не требуя GPU.
"""

import csv
import json

from int4_llm.evaluation.gemm_autotune import tiling_candidates
from int4_llm.evaluation.gemm_bench import (EXPERIMENT_GEMM_ONLY,
                                            GEMM_BENCH_CSV_COLUMNS,
                                            METHOD_BF16_GEMM,
                                            METHOD_INT4_FUSED,
                                            METHOD_INT4_FUSED_BIAS)
from int4_llm.evaluation.gemm_report import (AUTOTUNE_CSV_NAME,
                                             BENCH_CSV_NAME, RAW_JSON_NAME)
from int4_llm.paths import GEMM_RESULTS_DIR, RESULTS_DIR

BENCH_CSV = GEMM_RESULTS_DIR / BENCH_CSV_NAME
RAW_JSON = GEMM_RESULTS_DIR / RAW_JSON_NAME
AUTOTUNE_CSV = GEMM_RESULTS_DIR / AUTOTUNE_CSV_NAME

EXPECTED_CONFIGS = 12  # 4 уникальные формы x M=128/512/2048


def _bench_rows():
    with BENCH_CSV.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_bench_csv_matches_contract_schema():
    with BENCH_CSV.open(encoding="utf-8") as handle:
        header = tuple(next(csv.reader(handle)))
    assert header == GEMM_BENCH_CSV_COLUMNS


def test_bench_covers_all_shapes_and_M_for_six_methods():
    rows = _bench_rows()
    shapes = {(row["N"], row["K"]) for row in rows}
    assert shapes == {("2048", "2048"), ("512", "2048"), ("8192", "2048"),
                      ("2048", "8192")}
    by_shape_m = {(row["N"], row["K"], row["M"]) for row in rows}
    assert len(by_shape_m) == EXPECTED_CONFIGS
    for key in by_shape_m:
        methods = {row["method"] for row in rows
                   if (row["N"], row["K"], row["M"]) == key}
        assert len(methods) == 6, f"{key}: {methods}"


def test_speedup_column_self_consistent():
    """speedup int4 = median bf16 / median int4 на gemm_kernel_only."""
    rows = _bench_rows()
    medians = {(row["method"], row["N"], row["K"], row["M"]):
               float(row["median_ms"]) for row in rows
               if row["experiment"] == EXPERIMENT_GEMM_ONLY
               and row["median_ms"]}
    for row in rows:
        if row["method"] != METHOD_INT4_FUSED:
            continue
        key = (row["N"], row["K"], row["M"])
        expected = medians[(METHOD_BF16_GEMM, *key)] / medians[
            (METHOD_INT4_FUSED, *key)]
        assert float(row["speedup_vs_bf16"]) == round(expected, 4)


def test_tiling_columns_filled_only_for_int4_gemm_rows():
    for row in _bench_rows():
        tiled = bool(row["block_m"])
        assert tiled == (row["method"] in (METHOD_INT4_FUSED,
                                           METHOD_INT4_FUSED_BIAS))
        if tiled:
            assert row["block_k"] in {str(t["block_k"])
                                      for t in tiling_candidates(128)}


def test_raw_json_has_times_per_bench_row_and_selected_tiling():
    raw = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    runs = raw["runs"]
    assert len(runs) == len(_bench_rows())
    measurement_iters = raw["meta"]["iterations"]["final"]["measurement"]
    for run in runs.values():
        assert len(run["times_ms"]) == measurement_iters
    assert len(raw["meta"]["selected_tiling"]) == EXPECTED_CONFIGS
    for key, tile in raw["meta"]["selected_tiling"].items():
        assert tile in tiling_candidates(128), key


def test_autotune_csv_rows_are_all_candidates():
    with AUTOTUNE_CSV.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    per_config = EXPECTED_CONFIGS * len(tiling_candidates(128))
    assert len(rows) == per_config
    assert all(row["status"] in ("ok", "skipped") for row in rows)


def test_result_plots_exist():
    for name in ("latency.png", "speedup.png"):
        path = GEMM_RESULTS_DIR / name
        assert path.exists() and path.read_bytes().startswith(b"\x89PNG")


def test_environment_snapshot_records_limits():
    text = (RESULTS_DIR / "environment" / "environment_stage4.txt").read_text(
        encoding="utf-8")
    for key in ("power.limit", "power.default_limit", "clocks.max.sm",
                "cuda_driver", "triton_version"):
        assert f"gpu_{key}" in text or key in text, key
