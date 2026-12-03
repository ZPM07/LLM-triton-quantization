"""Этап 4: честное сравнение BF16 и INT4 GEMM на формах слоёв Llama-3.2-1B.

Фазы (ТЗ §этап 4): autotune тайлинга отдельно от измерений ->
gemm_kernel_only (BF16 x@W.T против INT4 fused) -> full_op_bias (F.linear
против INT4 с bias-эпилогом; bias синтетический, целевые слои Llama без bias)
-> reference_path (диагностический PyTorch-путь) -> weight_prep (квантизация
+ упаковка, в latency GEMM не входит). Сборка строк и запись артефактов —
в int4_llm.evaluation.gemm_report. --smoke — быстрая проверка фаз без
записи артефактов.
"""

import argparse
import csv
import logging
from datetime import datetime, timezone

import torch
import yaml

from int4_llm.evaluation.environment import (collect_environment_info,
                                             collect_gpu_limits_info)
from int4_llm.evaluation.gemm_autotune import (
    DEFAULT_AUTOTUNE_MEASUREMENT_ITERS, DEFAULT_AUTOTUNE_WARMUP_ITERS,
    autotune_case, tiling_candidates)
from int4_llm.evaluation.gemm_bench import (CASE_SEED,
                                            DEFAULT_MEASUREMENT_ITERS,
                                            DEFAULT_WARMUP_ITERS,
                                            EXPERIMENT_FULL_OP_BIAS,
                                            EXPERIMENT_GEMM_ONLY,
                                            EXPERIMENT_REFERENCE_PATH,
                                            EXPERIMENT_WEIGHT_PREP,
                                            METHOD_BF16_GEMM,
                                            METHOD_BF16_LINEAR_BIAS,
                                            METHOD_INT4_FUSED,
                                            METHOD_INT4_FUSED_BIAS,
                                            METHOD_INT4_PREP,
                                            METHOD_TORCH_REFERENCE,
                                            make_gemm_case)
from int4_llm.evaluation.gemm_report import (AUTOTUNE_CSV_NAME,
                                             BENCH_CSV_NAME,
                                             LATENCY_PNG_NAME, RAW_JSON_NAME,
                                             SPEEDUP_PNG_NAME,
                                             compute_speedups,
                                             record_measurement,
                                             write_artifacts)
from int4_llm.kernels.int4_gemm import int4_gemm, int4_gemm_reference
from int4_llm.kernels.pack import pack_int8_triton
from int4_llm.model.inspect import MODEL_LAYERS_COLUMNS
from int4_llm.paths import (CONFIGS_DIR, ENVIRONMENT_RESULTS_DIR,
                            GEMM_RESULTS_DIR, RESULTS_DIR)
from int4_llm.quantization.reference import quantize_weight_reference

logger = logging.getLogger(__name__)

CONFIG_PATH = CONFIGS_DIR / "llama_3_2_1b.yaml"
MODEL_LAYERS_PATH = RESULTS_DIR / "model_layers.csv"
ENV_SNAPSHOT_PATH = ENVIRONMENT_RESULTS_DIR / "environment_stage4.txt"
SMOKE_SHAPE = (512, 2048)
SMOKE_TILES = ({"block_m": 32, "block_n": 32, "block_k": 32, "num_warps": 4,
                "num_stages": 2},
               {"block_m": 16, "block_n": 32, "block_k": 32, "num_warps": 4,
                "num_stages": 4})
SMOKE_ITERS = {"warmup": 3, "measurement": 5}
SMOKE_AUTOTUNE_ITERS = {"warmup": 1, "measurement": 3}
AUTOTUNE_ITERS = {"warmup": DEFAULT_AUTOTUNE_WARMUP_ITERS,
                  "measurement": DEFAULT_AUTOTUNE_MEASUREMENT_ITERS}


def load_target_shapes() -> dict:
    """Уникальные (N, K) целевых слоёв -> имя первого встретившегося слоя."""
    with MODEL_LAYERS_PATH.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MODEL_LAYERS_COLUMNS:
            raise RuntimeError(f"Неожиданные колонки в {MODEL_LAYERS_PATH}")
        shapes: dict = {}
        for row in reader:
            if row["is_target_quantize"] != "1":
                continue
            shape = (int(row["out_features"]), int(row["in_features"]))
            shapes.setdefault(shape, row["layer_name"])
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        m_values = list(yaml.safe_load(handle)["gemm"]["m_values"])
    return {"shapes": shapes, "m_values": m_values}


def run_benchmark(*, smoke: bool, warmup_iters: int, measurement_iters: int,
                  device: str) -> dict:
    """Полный прогон этапа 4; возвращает данные артефактов (smoke — без записи).

    Делает ``device`` текущим CUDA-устройством: CUDA events пишутся в текущий
    поток, поэтому без смены устройства замеры на cuda:N (N != 0) тихо
    искажаются, а не отваливаются ошибкой.
    """
    requested = torch.device(device)
    if requested.type != "cuda":
        message = f"Этап 4 требует CUDA-устройство, получен {device}"
        logger.error(message)
        raise ValueError(message)
    if requested.index is not None:
        torch.cuda.set_device(requested)
    if smoke:
        shapes = {SMOKE_SHAPE: "smoke"}
        m_values = [128]
        candidates = list(SMOKE_TILES)
        iters = dict(SMOKE_ITERS)
        autotune_iters = dict(SMOKE_AUTOTUNE_ITERS)
    else:
        config = load_target_shapes()
        shapes = config["shapes"]
        m_values = config["m_values"]
        candidates = list(tiling_candidates(group_size=128))
        iters = {"warmup": warmup_iters, "measurement": measurement_iters}
        autotune_iters = dict(AUTOTUNE_ITERS)
    env = collect_environment_info(include_triton_smoke=False)
    meta_common = {"timestamp": datetime.now(timezone.utc).isoformat(),
                   "git_commit": env["git_commit"], "gpu_name": env["gpu_name"],
                   "torch_version": env["torch_version"],
                   "triton_version": env["triton_version"]}
    gpu_limits = collect_gpu_limits_info(
        torch.cuda.current_device() if torch.cuda.is_available() else 0)
    rows, raw_runs, autotune_rows, selected = [], {}, [], {}

    for (n, k), layer_name in shapes.items():
        for m in m_values:
            meta = dict(meta_common, layer_name=layer_name)
            case = make_gemm_case(n, k, m, seed=CASE_SEED, device=device)
            tune = autotune_case(case, candidates,
                                 warmup_iters=autotune_iters["warmup"],
                                 measurement_iters=autotune_iters["measurement"])
            if tune.best is None:
                raise RuntimeError(f"Autotune не дал ни одной рабочей "
                                   f"конфигурации для {layer_name} M={m}")
            selected[f"{layer_name}|M={m}"] = tune.best
            for tune_row in tune.rows:
                autotune_rows.append({
                    "timestamp": meta["timestamp"],
                    "git_commit": meta["git_commit"],
                    "layer_name": layer_name, "N": n, "K": k, "M": m,
                    **tune_row})
            logger.info(f"Autotune {layer_name} M={m}: best={tune.best}")

            record_measurement(
                rows, raw_runs, meta, case, EXPERIMENT_GEMM_ONLY,
                METHOD_BF16_GEMM,
                lambda case=case: case.x @ case.weight.t(), iters)
            record_measurement(
                rows, raw_runs, meta, case, EXPERIMENT_GEMM_ONLY,
                METHOD_INT4_FUSED,
                lambda case=case, tile=tune.best: int4_gemm(
                    case.x, case.packed, case.scales, case.n, case.k,
                    group_size=case.group_size, **tile),
                iters, tile=tune.best)
            record_measurement(
                rows, raw_runs, meta, case, EXPERIMENT_FULL_OP_BIAS,
                METHOD_BF16_LINEAR_BIAS,
                lambda case=case: torch.nn.functional.linear(
                    case.x, case.weight, case.bias), iters)
            record_measurement(
                rows, raw_runs, meta, case, EXPERIMENT_FULL_OP_BIAS,
                METHOD_INT4_FUSED_BIAS,
                lambda case=case, tile=tune.best: int4_gemm(
                    case.x, case.packed, case.scales, case.n, case.k,
                    case.group_size, bias=case.bias, **tile),
                iters, tile=tune.best)
            record_measurement(
                rows, raw_runs, meta, case, EXPERIMENT_REFERENCE_PATH,
                METHOD_TORCH_REFERENCE,
                lambda case=case: int4_gemm_reference(
                    case.x, case.packed, case.scales, case.n, case.k,
                    group_size=case.group_size), iters)
            record_measurement(
                rows, raw_runs, meta, case, EXPERIMENT_WEIGHT_PREP,
                METHOD_INT4_PREP,
                lambda case=case: pack_int8_triton(
                    quantize_weight_reference(
                        case.weight, group_size=case.group_size).q), iters)
    compute_speedups(rows)
    return {"rows": rows, "raw_runs": raw_runs,
            "autotune_rows": autotune_rows,
            "environment": env, "gpu_limits": gpu_limits, "device": device,
            "selected_tiling": selected,
            "iters": {"final": iters, "autotune": autotune_iters},
            "smoke": smoke}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="одна форма, минимум итераций, артефакты не писать")
    parser.add_argument("--warmup-iters", type=int, default=DEFAULT_WARMUP_ITERS)
    parser.add_argument("--measurement-iters", type=int,
                        default=DEFAULT_MEASUREMENT_ITERS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.warmup_iters < 0 or args.measurement_iters < 1:
        parser.error("--measurement-iters должен быть >= 1, "
                     "--warmup-iters >= 0")

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    result = run_benchmark(smoke=args.smoke, warmup_iters=args.warmup_iters,
                           measurement_iters=args.measurement_iters,
                           device=args.device)
    if args.smoke:
        for row in result["rows"]:
            print(f"{row['experiment']}/{row['method']}: median="
                  f"{row['median_ms']} ms, speedup={row['speedup_vs_bf16'] or '—'}")
        print(f"SMOKE OK, артефакты не записаны "
              f"(selected tiling: {result['selected_tiling']})")
        return
    write_artifacts(result, GEMM_RESULTS_DIR, ENV_SNAPSHOT_PATH)
    logger.info(f"Артефакты: {BENCH_CSV_NAME}, {RAW_JSON_NAME}, "
                f"{AUTOTUNE_CSV_NAME}, {LATENCY_PNG_NAME}, "
                f"{SPEEDUP_PNG_NAME}, {ENV_SNAPSHOT_PATH.name}")


if __name__ == "__main__":
    main()
