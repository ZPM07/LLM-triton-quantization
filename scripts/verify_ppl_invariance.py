"""Пересчёт perplexity этапа 6 двумя путями квантизации: reference и кернел.

Прогоняет одинаковую методику оценки (конфиг configs/llama_3_2_1b.yaml) дважды:
слои заменяются на CPU reference-путём (как в штатном прогоне этапа 6) и на GPU
Triton-кернелом квантизации. Совпадение total_nll подтверждает, что переключение
CUDA-пути QuantLinear.from_linear на кернел не меняет метрику. В results/ не
пишет: сверка с записанным results/perplexity/int4_ppl.csv — по выводу.
"""

import argparse
import os

from int4_llm.paths import CONFIGS_DIR, HF_HOME_DIR

os.environ["HF_HOME"] = str(HF_HOME_DIR)
# Офлайн до импорта transformers и datasets: флаги фиксируются при импорте.
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
import yaml

from int4_llm.evaluation.perplexity import (compute_perplexity_sliding,
                                            load_wikitext_test_tokens)
from int4_llm.model.replace_layers import replace_target_linear_layers


def run(label: str, model_id: str, group_size: int, seq_len: int, stride: int,
        input_ids: torch.Tensor, max_batches: int | None,
        quantize_on_cuda: bool) -> dict:
    """Квантует модель выбранным путём и считает perplexity на засчитанных окнах."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    if quantize_on_cuda:
        model = model.to("cuda")
    stats = replace_target_linear_layers(model, group_size=group_size)
    quantized_device = getattr(
        model.get_submodule(next(iter(stats.replaced_layers))),
        "scales").device
    model = model.to("cuda").eval()
    result = compute_perplexity_sliding(model, input_ids, seq_len=seq_len,
                                        stride=stride, max_batches=max_batches)
    print(f"[{label}] слоёв={len(stats.replaced_layers)} "
          f"квантизован_на={quantized_device}", flush=True)
    print(f"[{label}] окон={result['windows_used']}/{result['windows_total']} "
          f"total_nll={result['total_nll']!r} tokens={result['total_tokens']} "
          f"PPL={result['perplexity']!r}", flush=True)
    del model
    torch.cuda.empty_cache()
    return result


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Нужна GPU для оценки perplexity")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=None,
                        help="ограничить число окон (быстрая проверка)")
    args = parser.parse_args()
    if args.windows is not None:
        print(f"ОГРАНИЧЕНИЕ: {args.windows} окон — неполная оценка")

    config = yaml.safe_load(
        (CONFIGS_DIR / "llama_3_2_1b.yaml").read_text(encoding="utf-8"))
    ppl_config = config["perplexity"]
    model_id = config["model_id"]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    input_ids = load_wikitext_test_tokens(
        tokenizer, ppl_config["dataset"], ppl_config["dataset_config"],
        ppl_config["split"], revision=ppl_config["revision"])

    reference = run("reference (CPU) -> cuda", model_id,
                    config["quantization"]["group_size"],
                    ppl_config["sequence_length"], ppl_config["stride"],
                    input_ids, args.windows, quantize_on_cuda=False)
    kernel = run("Triton-кернел (cuda)", model_id,
                 config["quantization"]["group_size"],
                 ppl_config["sequence_length"], ppl_config["stride"], input_ids,
                 args.windows, quantize_on_cuda=True)

    same = (reference["total_nll"] == kernel["total_nll"]
            and reference["perplexity"] == kernel["perplexity"])
    print(f"Пути совпали побитово: {same}")
    print("Сверка с results/perplexity/int4_ppl.csv (полный прогон): "
          "total_nll 805939.763855, tokens 289075, PPL 16.248415")
    if args.windows is None and not same:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
