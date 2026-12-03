"""Графики ТЗ §9.3 (память весов и сравнение PPL) из сохранённых CSV.

Latency и speedup по слоям строит benchmark_int4_gemm.py (этап 4); здесь
добавляемые на финальном этапе два графика — память исходных и квантованных
весов и baseline PPL против INT4 PPL. Источник — только results/: артефакты
этапов 4 и 6.
"""

import csv

from int4_llm.evaluation.gemm_report import BENCH_CSV_NAME
from int4_llm.evaluation.plots import plot_ppl_comparison, plot_weight_memory
from int4_llm.paths import GEMM_RESULTS_DIR, PERPLEXITY_RESULTS_DIR

BENCH_CSV = GEMM_RESULTS_DIR / BENCH_CSV_NAME
WEIGHT_MEMORY_PNG = GEMM_RESULTS_DIR / "weight_memory.png"
PPL_COMPARISON_PNG = PERPLEXITY_RESULTS_DIR / "ppl_comparison.png"


def _read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _single_row(path):
    rows = _read_rows(path)
    if len(rows) != 1:
        raise ValueError(f"в {path.name} ожидалась одна строка прогона, "
                         f"найдено {len(rows)}")
    return rows[0]


def main():
    plot_weight_memory(_read_rows(BENCH_CSV), WEIGHT_MEMORY_PNG)
    print(f"Сохранено: {WEIGHT_MEMORY_PNG}")

    baseline = _single_row(PERPLEXITY_RESULTS_DIR / "baseline_ppl.csv")
    int4 = _single_row(PERPLEXITY_RESULTS_DIR / "int4_ppl.csv")
    plot_ppl_comparison([("baseline BF16", float(baseline["perplexity"])),
                         ("INT4 (G128)", float(int4["perplexity"]))],
                        PPL_COMPARISON_PNG)
    print(f"Сохранено: {PPL_COMPARISON_PNG}")


if __name__ == "__main__":
    main()
