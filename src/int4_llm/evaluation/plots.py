"""Графики проекта из сохранённых строк измерений (ТЗ §9.3).

Latency и speedup (этап 4) — из строк агрегированного benchmark-CSV,
GEMM-only и полная операция с bias отдельными группами; память весов и
сравнение PPL (этап 7) — из тех же CSV через scripts/make_plots.py.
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


def _weight_memory_pairs(rows: list) -> list:
    """(имя слоя, байты BF16, байты квантованных весов) по int4-строкам бенчмарка.

    Строки дедуплицируются по слою (замеров несколько по M); слои без
    заполненных байт квантования пропускаются.
    """
    pairs, seen = [], set()
    for row in rows:
        if row["method"] != METHOD_INT4_FUSED:
            continue
        name = row["layer_name"].rsplit(".", maxsplit=1)[-1]
        if name in seen or not row["total_quantized_bytes"]:
            continue
        seen.add(name)
        pairs.append((name, int(row["weight_bytes"]),
                      int(row["total_quantized_bytes"])))
    return pairs


def plot_weight_memory(rows: list, out_path) -> None:
    """Бары памяти весов BF16 против квантованных INT4 по замеренным слоям."""
    pairs = _weight_memory_pairs(rows)
    labels = [name for name, _, _ in pairs]
    x = range(len(pairs))
    width = 0.38

    figure, axes = plt.subplots(figsize=(max(6, 1.8 * len(pairs)), 4.5))
    axes.bar([i - width / 2 for i in x],
             [bf16 / 2**20 for _, bf16, _ in pairs], width, label="BF16")
    axes.bar([i + width / 2 for i in x],
             [quant / 2**20 for _, _, quant in pairs], width, label="INT4+scale")
    for i, (_, bf16, quant) in enumerate(pairs):
        axes.annotate(f"×{bf16 / quant:.2f}", (i + width / 2, quant / 2**20),
                      ha="center", va="bottom", fontsize=8)
    axes.set_ylabel("МБ")
    axes.set_yscale("log")
    axes.set_title("Память весов: BF16 против INT4+scale (замеренные слои)")
    axes.set_xticks(list(x), labels, fontsize=8)
    axes.legend()
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


def plot_ppl_comparison(perplexities: list, out_path) -> None:
    """Бары baseline и INT4 perplexity с дельтой; perplexities — [(метка, PPL)]."""
    labels = [label for label, _ in perplexities]
    values = [value for _, value in perplexities]

    figure, axes = plt.subplots(figsize=(5.5, 4.5))
    bars = axes.bar(labels, values, 0.5)
    for bar, value in zip(bars, values):
        axes.annotate(f"{value:.4f}", (bar.get_x() + bar.get_width() / 2, value),
                      ha="center", va="bottom", fontsize=9)
    if len(values) == 2 and values[0]:
        delta = (values[1] - values[0]) / values[0] * 100
        axes.set_title(f"WikiText-2 PPL: Δ {values[1] - values[0]:+.4f} "
                       f"({delta:+.1f}%)")
    axes.set_ylabel("perplexity")
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
