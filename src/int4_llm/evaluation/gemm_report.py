"""Сборка строк и артефактов результатов benchmark-а.

Одна строка benchmark-CSV — один замер (experiment, method, форма, M);
сырые времена всех повторов складываются в JSON с мета-данными прогона
(окружение, clock/power ограничения, seed кейсов, выбранный тайлинг,
числа итераций). ``compute_speedups`` вызывается после сбора всех строк:
speedup считается относительно baseline-метода того же эксперимента.
"""

import csv
import json
from pathlib import Path

from int4_llm.evaluation.environment import save_environment_snapshot
from int4_llm.evaluation.gemm_bench import (CASE_SEED, EXPERIMENT_FULL_OP_BIAS,
                                            EXPERIMENT_GEMM_ONLY,
                                            GEMM_BENCH_CSV_COLUMNS,
                                            METHOD_BF16_GEMM,
                                            METHOD_BF16_LINEAR_BIAS,
                                            METHOD_INT4_FUSED,
                                            METHOD_INT4_FUSED_BIAS,
                                            METHOD_INT4_PREP,
                                            METHOD_TORCH_REFERENCE,
                                            effective_tflops, measure_latency,
                                            rows_per_second)
from int4_llm.evaluation.memory import packing_memory_stats
from int4_llm.evaluation.plots import plot_latency_speedup

BENCH_CSV_NAME = "int4_gemm_bench.csv"
RAW_JSON_NAME = "int4_gemm_bench_raw.json"
AUTOTUNE_CSV_NAME = "autotune_int4_gemm.csv"
LATENCY_PNG_NAME = "latency.png"
SPEEDUP_PNG_NAME = "speedup.png"

AUTOTUNE_CSV_COLUMNS = ("timestamp", "git_commit", "layer_name", "N", "K", "M",
                        "block_m", "block_n", "block_k", "num_warps",
                        "num_stages", "median_ms", "status")
GEMM_METHODS = (METHOD_BF16_GEMM, METHOD_INT4_FUSED, METHOD_BF16_LINEAR_BIAS,
                METHOD_INT4_FUSED_BIAS, METHOD_TORCH_REFERENCE)
BASELINE_OF = {METHOD_INT4_FUSED: METHOD_BF16_GEMM,
               METHOD_INT4_FUSED_BIAS: METHOD_BF16_LINEAR_BIAS,
               METHOD_TORCH_REFERENCE: METHOD_BF16_GEMM}


def _fmt(value, digits: int = 6) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _base_row(meta: dict, experiment: str, method: str, case) -> dict:
    """Строка с идентификацией замера и байтами весов; метрики добавит _fill_stats."""
    stats_mem = packing_memory_stats(case.n, case.k, group_size=case.group_size)
    row = {column: "" for column in GEMM_BENCH_CSV_COLUMNS}
    row.update(timestamp=meta["timestamp"], git_commit=meta["git_commit"],
               gpu_name=meta["gpu_name"], torch_version=meta["torch_version"],
               triton_version=meta["triton_version"], experiment=experiment,
               method=method, layer_name=meta["layer_name"], M=case.m,
               N=case.n, K=case.k, group_size=case.group_size,
               weight_bytes=stats_mem.original_bytes)
    if method in (METHOD_INT4_FUSED, METHOD_INT4_FUSED_BIAS,
                  METHOD_TORCH_REFERENCE, METHOD_INT4_PREP):
        row.update(packed_weight_bytes=stats_mem.packed_int8_bytes,
                   scale_bytes=stats_mem.scale_bytes,
                   total_quantized_bytes=stats_mem.total_int8_bytes,
                   compression_ratio=_fmt(stats_mem.compression_ratio_int8, 4))
    return row


def _fill_stats(row: dict, stats, case, iters: dict, tile=None) -> None:
    row.update(median_ms=_fmt(stats.median_ms), mean_ms=_fmt(stats.mean_ms),
               std_ms=_fmt(stats.std_ms), p95_ms=_fmt(stats.p95_ms),
               warmup_iters=iters["warmup"],
               measurement_iters=iters["measurement"],
               vram_peak_allocated_bytes=stats.vram_peak_allocated_bytes,
               vram_peak_reserved_bytes=stats.vram_peak_reserved_bytes)
    if row["method"] in GEMM_METHODS:
        row.update(tflops=_fmt(effective_tflops(case.m, case.n, case.k,
                                                stats.median_ms), 4),
                   rows_per_second=_fmt(rows_per_second(case.m,
                                                        stats.median_ms), 1))
    if tile is not None:
        row.update({key: tile[key] for key in
                    ("block_m", "block_n", "block_k", "num_warps",
                     "num_stages")})


def record_measurement(rows: list, raw_runs: dict, meta: dict, case,
                       experiment: str, method: str, fn, iters: dict,
                       tile=None) -> None:
    """Меряет ``fn`` и добавляет агрегатную строку и сырую запись прогона.

    Ключ сырой записи уникален для (experiment, method, слой, M) — слои
    уникальны форме, поэтому перезаписи строк не бывает.
    """
    stats = measure_latency(fn, warmup_iters=iters["warmup"],
                            measurement_iters=iters["measurement"])
    row = _base_row(meta, experiment, method, case)
    _fill_stats(row, stats, case, iters, tile)
    rows.append(row)
    raw_runs[f"{experiment}|{method}|{meta['layer_name']}|M={case.m}"] = {
        "experiment": experiment, "method": method,
        "layer_name": meta["layer_name"],
        "M": case.m, "N": case.n, "K": case.k, "tiling": tile,
        "times_ms": stats.times_ms,
        "vram_peak_allocated_bytes": stats.vram_peak_allocated_bytes,
        "vram_peak_reserved_bytes": stats.vram_peak_reserved_bytes}


def compute_speedups(rows: list) -> None:
    """Заполняет speedup_vs_bf16: медиана baseline-метода / медиана метода."""
    medians = {(row["experiment"], row["method"], row["N"], row["K"], row["M"]):
               float(row["median_ms"]) for row in rows if row["median_ms"]}
    for row in rows:
        if row["method"] == METHOD_INT4_PREP or not row["median_ms"]:
            continue
        baseline = BASELINE_OF.get(row["method"])
        if baseline is None:
            row["speedup_vs_bf16"] = "1.0"
            continue
        base_experiment = (EXPERIMENT_FULL_OP_BIAS
                           if baseline == METHOD_BF16_LINEAR_BIAS
                           else EXPERIMENT_GEMM_ONLY)
        base_ms = medians.get((base_experiment, baseline, row["N"], row["K"],
                               row["M"]))
        if base_ms is not None:
            row["speedup_vs_bf16"] = _fmt(base_ms / float(row["median_ms"]), 4)


def _write_csv(path: Path, columns: tuple, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_artifacts(result: dict, gemm_dir: Path,
                    env_snapshot: Path) -> None:
    """Пишет все артефакты benchmark-а: CSV, raw JSON, autotune CSV, PNG, снимок."""
    _write_csv(gemm_dir / BENCH_CSV_NAME, GEMM_BENCH_CSV_COLUMNS,
               result["rows"])
    _write_csv(gemm_dir / AUTOTUNE_CSV_NAME, AUTOTUNE_CSV_COLUMNS,
               result["autotune_rows"])
    raw = {"meta": {"environment": result["environment"],
                    "gpu_limits": result["gpu_limits"],
                    "case_seed": CASE_SEED,
                    "device": result["device"],
                    "selected_tiling": result["selected_tiling"],
                    "iterations": result["iters"]},
           "runs": result["raw_runs"]}
    (gemm_dir / RAW_JSON_NAME).write_text(
        json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    plot_latency_speedup(result["rows"], gemm_dir / LATENCY_PNG_NAME,
                         gemm_dir / SPEEDUP_PNG_NAME)
    save_environment_snapshot(
        env_snapshot, include_triton_smoke=False,
        extra_info={f"gpu_{key}": value
                    for key, value in result["gpu_limits"].items()})
