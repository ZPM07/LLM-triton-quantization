"""Этап 0: BF16 baseline латентности GEMM на реальных формах слоёв модели.

Формы (N, K) берутся из results/model_layers.csv (целевые слои), M — из
configs/llama_3_2_1b.yaml. Артефакты: results/benchmarks/baseline_gemm.csv
(агрегаты, колонки зафиксированы контрактом) и baseline_gemm_raw.json
(сырые времена итераций). --smoke — быстрый запуск на одной форме.
"""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from int4_llm.evaluation.benchmark import (BENCHMARK_CSV_COLUMNS,
                                           benchmark_gemm_bf16)
from int4_llm.evaluation.environment import get_git_commit
from int4_llm.model.inspect import MODEL_LAYERS_COLUMNS
from int4_llm.paths import BENCHMARK_RESULTS_DIR, CONFIGS_DIR, RESULTS_DIR

CONFIG_PATH = CONFIGS_DIR / "llama_3_2_1b.yaml"
MODEL_LAYERS_PATH = RESULTS_DIR / "model_layers.csv"
OUTPUT_PATH = BENCHMARK_RESULTS_DIR / "baseline_gemm.csv"
RAW_JSON_PATH = BENCHMARK_RESULTS_DIR / "baseline_gemm_raw.json"


def load_target_shapes(layers_csv: Path) -> dict[tuple[int, int], str]:
    """Уникальные (N, K) целевых слоёв -> первое встретившееся имя слоя."""
    shapes: dict[tuple[int, int], str] = {}
    with layers_csv.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MODEL_LAYERS_COLUMNS:
            raise RuntimeError(f"Неожиданные колонки в {layers_csv}: {reader.fieldnames}")
        for row in reader:
            if row["is_target_quantize"] != "1":
                continue
            shapes.setdefault((int(row["out_features"]), int(row["in_features"])),
                              row["layer_name"])
    return shapes


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="одна форма, короткие замеры (проверка работоспособности)")
    parser.add_argument("--warmup-iters", type=int, default=25)
    parser.add_argument("--measurement-iters", type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Нужна GPU для замера BF16 GEMM")
    if not MODEL_LAYERS_PATH.exists():
        raise RuntimeError(f"Нет {MODEL_LAYERS_PATH}, сначала запустите inspect_model.py")

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    m_values = list(config["gemm"]["m_values"])
    shapes = load_target_shapes(MODEL_LAYERS_PATH)
    if args.smoke:
        m_values, shapes = m_values[:1], dict(list(shapes.items())[:1])
        args.warmup_iters, args.measurement_iters = 3, 5
        print("SMOKE-режим: укороченный прогон, CSV не перезаписывается")

    import triton

    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
    }
    raw: dict[str, dict] = {}
    rows = []
    for (n, k), layer_name in shapes.items():
        for m in m_values:
            result = benchmark_gemm_bf16(m, n, k, warmup_iters=args.warmup_iters,
                                         measurement_iters=args.measurement_iters)
            raw[f"{layer_name}|M={m}"] = {
                "M": m, "N": n, "K": k, "times_ms": result["times_ms"],
            }
            rows.append({
                **meta,
                "dtype": "bfloat16",
                "method": "bf16_baseline",
                "layer_name": layer_name,
                "M": m, "N": n, "K": k,
                "group_size": "", "packing": "",
                "warmup_iters": args.warmup_iters,
                "measurement_iters": args.measurement_iters,
                "median_ms": f"{result['median_ms']:.6f}",
                "mean_ms": f"{result['mean_ms']:.6f}",
                "std_ms": f"{result['std_ms']:.6f}",
                "p95_ms": f"{result['p95_ms']:.6f}",
                "tokens_per_second": f"{m / (result['median_ms'] / 1000):.1f}",
                "speedup": "1.0",
                "weight_bytes": result["weight_bytes"],
                "scale_bytes": "", "total_quant_bytes": "",
            })
            print(f"M={m:>5} {layer_name} ({n}x{k}): "
                  f"median {result['median_ms']:.3f} мс")

    if args.smoke:
        print(f"SMOKE OK: {len(rows)} замеров, артефакты не записаны")
        return

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=BENCHMARK_CSV_COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    RAW_JSON_PATH.write_text(json.dumps(raw), encoding="utf-8")
    print(f"Сохранено: {OUTPUT_PATH} ({len(rows)} строк), {RAW_JSON_PATH}")


if __name__ == "__main__":
    main()
