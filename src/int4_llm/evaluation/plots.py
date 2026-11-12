"""Графики этапа 4: latency BF16 против INT4 и speedup (критерий приёмки ТЗ).

Строятся из строк агрегированного benchmark-CSV; GEMM-only и полная операция
с bias показываются отдельными группами.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from int4_llm.evaluation.gemm_bench import (EXPERIMENT_FULL_OP_BIAS,
                                            EXPERIMENT_GEMM_ONLY,
                                            METHOD_BF16_GEMM,
                                            METHOD_BF16_LINEAR_BIAS,
                                            METHOD_INT4_FUSED,
                                            METHOD_INT4_FUSED_BIAS)

LATENCY_BASELINES = {
    EXPERIMENT_GEMM_ONLY: (METHOD_BF16_GEMM, METHOD_INT4_FUSED),
    EXPERIMENT_FULL_OP_BIAS: (METHOD_BF16_LINEAR_BIAS, METHOD_INT4_FUSED_BIAS),
}


def _pairs(rows: list) -> list:
    """(метка, baseline-значение, int4-значение) по порядку появления строк."""
    by_group = {}
    for row in rows:
        experiment = row["experiment"]
        if experiment not in LATENCY_BASELINES:
            continue
        key = (experiment, int(row["N"]), int(row["K"]), int(row["M"]))
        by_group.setdefault(key, {})[row["method"]] = row
    pairs = []
    for (experiment, n, k, m), methods in by_group.items():
        baseline_method, int4_method = LATENCY_BASELINES[experiment]
        baseline, int4 = methods.get(baseline_method), methods.get(int4_method)
        if baseline is None or int4 is None:
            continue
        if not (baseline["median_ms"] and int4["median_ms"]
                and int4["speedup_vs_bf16"]):
            continue
        label = f"{experiment}\nN={n} K={k} M={m}"
        pairs.append((label, float(baseline["median_ms"]),
                      float(int4["median_ms"]), float(int4["speedup_vs_bf16"])))
    return pairs


def plot_latency_speedup(rows: list, latency_path, speedup_path) -> None:
    """Пишет два PNG: сгруппированные бары latency и бары speedup с линией 1.0."""
    pairs = _pairs(rows)
    labels = [pair[0] for pair in pairs]
    x = range(len(pairs))
    width = 0.38

    figure, axes = plt.subplots(figsize=(max(8, 2.2 * len(pairs)), 4.5))
    axes.bar([i - width / 2 for i in x], [pair[1] for pair in pairs],
             width, label="BF16 baseline")
    axes.bar([i + width / 2 for i in x], [pair[2] for pair in pairs],
             width, label="INT4 fused")
    axes.set_yscale("log")
    axes.set_ylabel("median latency, мс")
    axes.set_title("Этап 4: latency GEMM (BF16 против INT4 fused)")
    axes.set_xticks(list(x), labels, fontsize=7)
    axes.legend()
    figure.tight_layout()
    figure.savefig(latency_path, dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(figsize=(max(8, 2.2 * len(pairs)), 4.5))
    axes.bar(list(x), [pair[3] for pair in pairs], 0.6, label="INT4 / BF16")
    axes.axhline(1.0, color="black", linewidth=1, linestyle="--",
                 label="parity (speedup = 1)")
    axes.set_ylabel("speedup (BF16 latency / INT4 latency)")
    axes.set_title("Этап 4: ускорение INT4 относительно BF16")
    axes.set_xticks(list(x), labels, fontsize=7)
    axes.legend()
    figure.tight_layout()
    figure.savefig(speedup_path, dpi=150)
    plt.close(figure)
