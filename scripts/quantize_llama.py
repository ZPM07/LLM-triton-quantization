"""Этап 5: интеграция QuantLinear в Llama-3.2-1B.

Порядок: baseline logits → сверка одного слоя с reference → forward одного
блока → послойные ошибки квантизации весов → программная замена и учёт байт
→ forward квантованной модели и сравнение logits с baseline → сохранение
quantized checkpoint → загрузка без повторной квантизации (HF_HUB_OFFLINE) и
побитовая сверка logits. Артефакты: results/quantization/*,
models/checkpoints/*.pt (gitignored).
"""

import argparse
import csv
import json
import os
from copy import deepcopy
from datetime import datetime, timezone

import torch
from torch import nn

from int4_llm.evaluation.environment import get_git_commit
from int4_llm.layers.quant_linear import QuantLinear
from int4_llm.model.checkpoint import (load_quantized_model_from_config,
                                       save_quantized_model)
from int4_llm.model.inspect import discover_linear_layers
from int4_llm.model.replace_layers import replace_target_linear_layers
from int4_llm.paths import (CONFIGS_DIR, HF_HOME_DIR, QUANTIZATION_RESULTS_DIR,
                            QUANTIZED_CHECKPOINT_NAME, QUANTIZED_MODELS_DIR,
                            RESULTS_DIR)
from int4_llm.quantization.reference import (compute_quantization_error,
                                             dequantize_weight_reference,
                                             quantize_weight_reference)

CONFIG_PATH = CONFIGS_DIR / "llama_3_2_1b.yaml"
CHECKPOINT_NAME = QUANTIZED_CHECKPOINT_NAME
GROUP_SIZE = 128
TOL = {"rtol": 0.02, "atol": 0.02}

PROMPTS = (
    "The quick brown fox jumps over the lazy dog. Machine learning models "
    "compress knowledge into the weights of their linear layers.",
    "In a hole in the ground there lived a hobbit. Not a nasty, dirty, wet "
    "hole, filled with the ends of worms and an oozy smell.",
    "Triton kernels fuse dequantization with matrix multiplication, so the "
    "full-precision weight matrix is never materialized in memory.",
)

LOGITS_CSV_COLUMNS = (
    "timestamp", "git_commit", "model_id", "group_size", "prompt_id",
    "n_tokens", "mean_abs_diff", "max_abs_diff", "top1_agreement",
    "mean_kl_baseline_vs_quant",
)
WEIGHT_ERRORS_CSV_COLUMNS = (
    "layer_name", "out_features", "in_features", "mae", "rmse",
    "max_abs_error",
)


def collect_logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Logits bf16 (cpu) для одного входа; no_grad — обычный тензор, не inference."""
    with torch.no_grad():
        return model(input_ids).logits.cpu()


def check_layer_against_reference(model, input_ids: torch.Tensor) -> None:
    """Один реальный слой: квантованный forward против reference-эталонов
    (на CUDA считает Triton-кернел)."""
    module = model.model.layers[0].self_attn.q_proj
    quant = QuantLinear.from_linear(module, group_size=GROUP_SIZE)
    with torch.no_grad():
        x = model.model.embed_tokens(input_ids).to(module.weight.dtype)
        actual = quant(x).float()
        quantized = quantize_weight_reference(module.weight.detach(),
                                              group_size=GROUP_SIZE)
        weight = dequantize_weight_reference(quantized, group_size=GROUP_SIZE,
                                             output_dtype=torch.float32)
        expected = (x.float() @ weight.t()).to(module.weight.dtype).float()
        diff = (actual - expected).abs()
    torch.testing.assert_close(actual, expected, **TOL)
    print(f"Слой self_attn.q_proj блока 0: max|diff| с reference {diff.max():.5f} "
          f"(допуск rtol=atol={TOL['rtol']}) — OK")


def check_single_block(model, input_ids: torch.Tensor) -> None:
    """Forward блока со всеми Linear→QuantLinear на копии блока (модель цела)."""
    block = model.model.layers[0]
    with torch.no_grad():
        hidden = model.model.embed_tokens(input_ids)
        position_ids = torch.arange(input_ids.shape[1],
                                    device=input_ids.device).unsqueeze(0)
        position_embeddings = model.model.rotary_emb(hidden, position_ids)
        block_kwargs = {"position_embeddings": position_embeddings}
        baseline_out = block(hidden, **block_kwargs)[0]

    block_copy = deepcopy(block)
    for module in list(block_copy.modules()):
        for attr, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, attr,
                        QuantLinear.from_linear(child, group_size=GROUP_SIZE))
    with torch.no_grad():
        quant_out = block_copy(hidden, **block_kwargs)[0]
        if not torch.isfinite(quant_out).all():
            raise RuntimeError("Forward квантованного блока вернул NaN/Inf")
        diff = (quant_out.float() - baseline_out.float()).abs()
    print(f"Блок 0 с QuantLinear: forward OK, max|diff| с baseline {diff.max():.5f}, "
          f"mean {diff.mean():.6f}")


def collect_weight_errors(model) -> list[dict]:
    """MAE/RMSE/max по весам каждого целевого слоя (исходник против dequant)."""
    rows = []
    for info in discover_linear_layers(model):
        if not info.is_target_quantize:
            continue
        parent_name, _, attribute = info.layer_name.rpartition(".")
        module = getattr(model.get_submodule(parent_name), attribute)
        quantized = quantize_weight_reference(module.weight.detach(),
                                              group_size=GROUP_SIZE)
        restored = dequantize_weight_reference(quantized, group_size=GROUP_SIZE)
        error = compute_quantization_error(module.weight.detach(), restored)
        rows.append({"layer_name": info.layer_name,
                     "out_features": info.out_features,
                     "in_features": info.in_features,
                     "mae": error.mae, "rmse": error.rmse,
                     "max_abs_error": error.max_abs_error})
    return rows


def logits_metrics(baseline: torch.Tensor, quantized: torch.Tensor) -> dict:
    """Агрегаты сравнения logits (FP32): abs-разности, top-1, KL baseline||quant."""
    base = baseline.float()
    quant = quantized.float()
    with torch.no_grad():
        log_p = torch.log_softmax(base, dim=-1)
        log_q = torch.log_softmax(quant, dim=-1)
        kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()
    diff = (base - quant).abs()
    return {
        "n_tokens": base.shape[0] * base.shape[1],
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff": float(diff.max()),
        "top1_agreement": float((base.argmax(-1) == quant.argmax(-1))
                                .float().mean()),
        "mean_kl_baseline_vs_quant": float(kl),
    }


def target_bytes_from_inventory() -> int:
    """Сумма weight_bytes целевых слоёв из results/model_layers.csv (этап 0)."""
    total = 0
    with open(RESULTS_DIR / "model_layers.csv", newline="",
              encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["is_target_quantize"] in {"1", "True"}:
                total += int(row["weight_bytes"])
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="один промпт вместо трёх, артефакты в results/ "
                             "не писать (состав шагов тот же)")
    args = parser.parse_args()

    import yaml

    os.environ["HF_HOME"] = str(HF_HOME_DIR)
    # Офлайн до импорта transformers: huggingface_hub фиксирует флаг при
    # импорте, всё берётся из локального кэша (сеть не нужна и на шаге 8).
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    model_id = config["model_id"]
    prompts = PROMPTS[:1] if args.smoke else PROMPTS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    timestamp = datetime.now(timezone.utc).isoformat()
    print(f"Модель: {model_id}, device: {device}, промптов: {len(prompts)}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16).to(device).eval()

    # 1. Baseline logits до замены (эталон сравнения).
    inputs = [tokenizer(text, return_tensors="pt").input_ids.to(device)
              for text in prompts]
    baseline_logits = [collect_logits(model, ids) for ids in inputs]

    # 2-3. Проверки одного слоя и одного блока относительно baseline/reference.
    check_layer_against_reference(model, inputs[0])
    check_single_block(model, inputs[0])

    # 4. Ошибки квантизации весов целевых слоёв (до освобождения исходников).
    error_rows = collect_weight_errors(model)
    if not error_rows:
        raise RuntimeError(
            "В модели нет целевых nn.Linear (Linear внутри ModuleList) — "
            "квантовать нечего")
    worst = max(error_rows, key=lambda row: row["max_abs_error"])
    print(f"Ошибки квантизации весов: слоёв {len(error_rows)}, "
          f"max max_abs_error {worst['max_abs_error']:.5f} ({worst['layer_name']})")
    if not args.smoke:
        errors_path = QUANTIZATION_RESULTS_DIR / "layer_weight_errors.csv"
        with open(errors_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=WEIGHT_ERRORS_CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(error_rows)
        print(f"Сохранено: {errors_path}")

    # 5. Программная замена и учёт байт.
    stats = replace_target_linear_layers(model, group_size=GROUP_SIZE)
    inventory_bytes = target_bytes_from_inventory()
    print(f"Заменено слоёв: {len(stats.replaced_layers)}, "
          f"пропущено: {len(stats.skipped_layers)}")
    print(f"Целевые веса (учёт по фактическим тензорам): "
          f"{stats.original_bytes} -> {stats.quantized_bytes} байт, "
          f"сжатие x{stats.compression_ratio:.3f}")
    if stats.original_bytes != inventory_bytes:
        raise RuntimeError(
            f"Учёт байт не сходится с results/model_layers.csv: "
            f"{stats.original_bytes} != {inventory_bytes}")

    # 6. Forward квантованной модели и сравнение logits с baseline.
    quant_logits = [collect_logits(model, ids) for ids in inputs]
    with torch.inference_mode():
        inference_logits = model(inputs[0]).logits.cpu()
    if not torch.equal(inference_logits, quant_logits[0]):
        raise RuntimeError("Logits в inference_mode отличаются от no_grad")
    print("Forward квантованной модели в inference_mode: побитово совпал с no_grad")
    logits_rows = []
    for index, (base, quant) in enumerate(zip(baseline_logits, quant_logits)):
        if not torch.isfinite(quant).all():
            raise RuntimeError(f"Квантованная модель: NaN/Inf в logits промпта {index}")
        metrics = logits_metrics(base, quant)
        logits_rows.append({"timestamp": timestamp,
                            "git_commit": get_git_commit(),
                            "model_id": model_id, "group_size": GROUP_SIZE,
                            "prompt_id": index, **metrics})
    for row in logits_rows:
        print(f"Промпт {row['prompt_id']}: max|Δlogits| {row['max_abs_diff']:.4f}, "
              f"top-1 совпадений {row['top1_agreement']:.3f}, "
              f"KL {row['mean_kl_baseline_vs_quant']:.5f}")
    if not args.smoke:
        logits_path = QUANTIZATION_RESULTS_DIR / "logits_comparison.csv"
        with open(logits_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=LOGITS_CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(logits_rows)
        print(f"Сравнение logits сохранено: {logits_path}")

    # 7. Сохранение quantized checkpoint.
    checkpoint_path = save_quantized_model(
        model, QUANTIZED_MODELS_DIR / CHECKPOINT_NAME,
        metadata={"model_id": model_id, "group_size": GROUP_SIZE,
                  "replaced_layers": len(stats.replaced_layers),
                  "original_bytes": stats.original_bytes,
                  "quantized_bytes": stats.quantized_bytes,
                  "git_commit": get_git_commit()})
    print(f"Checkpoint: {checkpoint_path} "
          f"({checkpoint_path.stat().st_size} байт)")

    # 8. Загрузка без повторной квантизации: офлайн включён с самого запуска,
    # baseline-веса не скачиваются и не квантуются заново.
    del model
    torch.cuda.empty_cache()
    loaded_model, _ = load_quantized_model_from_config(
        checkpoint_path, group_size=GROUP_SIZE, device=device)
    loaded_model.eval()
    for index, (ids, reference) in enumerate(zip(inputs, quant_logits)):
        loaded_logits = collect_logits(loaded_model, ids)
        if not torch.equal(loaded_logits, reference):
            diff = (loaded_logits.float() - reference.float()).abs().max()
            raise RuntimeError(
                f"Logits загруженной модели не совпали побитово по промпту "
                f"{index} (max|diff| {float(diff)})")
    print("Загрузка checkpoint офлайн: logits побитово совпали — "
          "повторной квантизации нет")

    stats_json = json.dumps({
        "timestamp": timestamp,
        "git_commit": get_git_commit(),
        "model_id": model_id,
        "group_size": GROUP_SIZE,
        "replaced_layers": len(stats.replaced_layers),
        "skipped_layers": list(stats.skipped_layers),
        "original_bytes": stats.original_bytes,
        "quantized_bytes": stats.quantized_bytes,
        "compression_ratio": stats.compression_ratio,
        "inventory_weight_bytes": inventory_bytes,
        "checkpoint_path": str(checkpoint_path.relative_to(
            checkpoint_path.parents[2])),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_logits_bitwise_equal": True,
    }, ensure_ascii=False, indent=2) + "\n"
    if args.smoke:
        print("SMOKE: артефакты в results/ не записаны "
              "(checkpoint в models/ записан)")
    else:
        stats_path = QUANTIZATION_RESULTS_DIR / "replacement_stats.json"
        stats_path.write_text(stats_json, encoding="utf-8")
        print(f"Статистика замены: {stats_path}")


if __name__ == "__main__":
    main()
