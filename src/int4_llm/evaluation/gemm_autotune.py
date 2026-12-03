"""Autotune тайлинга INT4 GEMM отдельно от финальных измерений (ТЗ этап 4).

Сетка кандидатов удовлетворяет валидации кернела: степени двойки >= 16 и
``group_size % block_k == 0``. Конфигурации, не влезшие в shared memory или
упавшие при компиляции, помечаются skipped и не влияют на выбор.
"""

import logging
from dataclasses import dataclass

from int4_llm.evaluation.gemm_bench import GemmCase, measure_latency
from int4_llm.kernels.int4_gemm import int4_gemm

logger = logging.getLogger(__name__)

BLOCK_M_SIZES = (16, 32, 64, 128)
BLOCK_N_SIZES = (32, 64, 128)
BLOCK_K_SIZES = (32, 64, 128)
NUM_WARPS_SIZES = (4, 8)
NUM_STAGES_SIZES = (2, 4)

DEFAULT_AUTOTUNE_WARMUP_ITERS = 3
DEFAULT_AUTOTUNE_MEASUREMENT_ITERS = 10


@dataclass(frozen=True)
class AutotuneResult:
    """Лучший тайлинг по медиане (None, если ни одна конфигурация не завелась)."""

    best: dict | None
    rows: list


def tiling_candidates(group_size: int = 128) -> tuple[dict, ...]:
    """Все валидные для кернела комбинации тайлинга при данном group_size."""
    candidates = []
    for block_m in BLOCK_M_SIZES:
        for block_n in BLOCK_N_SIZES:
            for block_k in BLOCK_K_SIZES:
                if group_size % block_k != 0:
                    continue
                for num_warps in NUM_WARPS_SIZES:
                    for num_stages in NUM_STAGES_SIZES:
                        candidates.append({"block_m": block_m, "block_n": block_n,
                                           "block_k": block_k,
                                           "num_warps": num_warps,
                                           "num_stages": num_stages})
    return tuple(candidates)


def autotune_case(case: GemmCase, candidates: list | tuple, *,
                  warmup_iters: int = DEFAULT_AUTOTUNE_WARMUP_ITERS,
                  measurement_iters: int = DEFAULT_AUTOTUNE_MEASUREMENT_ITERS,
                  ) -> AutotuneResult:
    """Меряет каждый кандидат на кейсе; возвращает выбор и строку на кандидата.

    Строка кандидата: параметры тайлинга, median_ms (None у skipped) и статус —
    их пишет autotune-CSV для воспроизводимости выбора.
    """
    rows = []
    best_tile = None
    best_median = None
    for tile in candidates:
        row = dict(tile)
        try:
            stats = measure_latency(
                lambda: int4_gemm(case.x, case.packed, case.scales, case.n,
                                  case.k, group_size=case.group_size, **tile),
                warmup_iters=warmup_iters,
                measurement_iters=measurement_iters)
        except Exception as exc:
            logger.error(f"Autotune: конфигурация {tile} отбракована "
                         f"({type(exc).__name__}): {str(exc)[:200]}")
            row.update(median_ms=None, status="skipped")
        else:
            row.update(median_ms=stats.median_ms, status="ok")
            if best_median is None or stats.median_ms < best_median:
                best_median = stats.median_ms
                best_tile = dict(tile)
        rows.append(row)
    return AutotuneResult(best=best_tile, rows=rows)
