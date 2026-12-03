"""Оценка perplexity на WikiText-2 (test split) методом скользящих окон.

Режимы: --model baseline — BF16 эталон; --model int4 — та же модель, у которой
все Linear decoder-блоков заменены на INT4 QuantLinear (замена этапа 5).
Методика (int4_llm.evaluation.perplexity) и параметры seq_len/stride из
configs/llama_3_2_1b.yaml идентичны в обоих режимах. Артефакты:
results/perplexity/baseline_ppl.csv / int4_ppl.csv (колонки зафиксированы
контрактом). --max-batches ограничивает число окон (smoke, CSV не пишет).
"""

import argparse
import csv
import os

import torch

from int4_llm.evaluation.environment import get_git_commit
from int4_llm.evaluation.perplexity import (PPL_CSV_COLUMNS, build_ppl_row,
                                            compute_perplexity_sliding,
                                            load_wikitext_test_tokens)
from int4_llm.paths import HF_HOME_DIR, PERPLEXITY_RESULTS_DIR

INT4_WEIGHT_DTYPE = "int4_packed(int8+fp16 scales), activations bfloat16"


def build_model(model_id: str, mode: str,
                quant_config: dict) -> tuple[torch.nn.Module, dict]:
    """Собирает модель для оценки: BF16 эталон или INT4-квантизованные Linear блоков."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_id,
                                                 torch_dtype=torch.bfloat16)
    if mode == "baseline":
        meta = {"weight_dtype": "bfloat16", "quant_method": "none",
                "group_size": "", "quantized_layers": "none"}
        return model, meta

    from int4_llm.model.replace_layers import replace_target_linear_layers

    stats = replace_target_linear_layers(
        model, group_size=quant_config["group_size"])
    quantized_layers = (
        f"all_decoder_linear({len(stats.replaced_layers)}); kept: "
        + ", ".join(stats.skipped_layers))
    meta = {"weight_dtype": INT4_WEIGHT_DTYPE,
            "quant_method": quant_config["method"],
            "group_size": quant_config["group_size"],
            "quantized_layers": quantized_layers}
    return model, meta


def main():
    os.environ["HF_HOME"] = str(HF_HOME_DIR)

    import yaml

    from int4_llm.paths import CONFIGS_DIR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("baseline", "int4"),
                        default="baseline",
                        help="оцениваемая модель: BF16 эталон или INT4")
    parser.add_argument("--max-batches", type=int, default=None,
                        help="ограничить число окон (smoke-проверка)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Нужна GPU для оценки perplexity")

    config = yaml.safe_load(
        (CONFIGS_DIR / "llama_3_2_1b.yaml").read_text(encoding="utf-8"))
    perplexity_config = config["perplexity"]
    model_id = config["model_id"]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model, meta = build_model(model_id, args.model,
                              config["quantization"])
    model = model.to("cuda").eval()

    input_ids = load_wikitext_test_tokens(
        tokenizer, perplexity_config["dataset"],
        perplexity_config["dataset_config"], perplexity_config["split"],
        revision=perplexity_config["revision"])
    print(f"Токенов в сплите: {input_ids.numel()}")

    result = compute_perplexity_sliding(
        model, input_ids,
        seq_len=perplexity_config["sequence_length"],
        stride=perplexity_config["stride"], max_batches=args.max_batches)
    partial = result["windows_used"] < result["windows_total"]
    print(f"Окон: {result['windows_used']}/{result['windows_total']}, "
          f"токенов засчитано: {result['total_tokens']}, "
          f"PPL: {result['perplexity']:.4f}"
          + (" (SMOKE, неполная оценка)" if partial else ""))

    if partial:
        print("SMOKE OK: CSV не перезаписывается")
        return

    row = build_ppl_row(
        {"git_commit": get_git_commit(), "model_id": model_id,
         "dataset": perplexity_config["dataset"],
         "dataset_config": perplexity_config["dataset_config"],
         "split": perplexity_config["split"], "tokenizer_id": model_id,
         "sequence_length": perplexity_config["sequence_length"],
         "stride": perplexity_config["stride"], **meta},
        result)
    output_path = PERPLEXITY_RESULTS_DIR / f"{args.model}_ppl.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PPL_CSV_COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    print(f"Сохранено: {output_path}")


if __name__ == "__main__":
    main()
