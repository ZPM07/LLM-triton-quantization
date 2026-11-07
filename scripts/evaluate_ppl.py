"""Этап 0: baseline perplexity BF16 модели на WikiText-2 (test split).

Методика скользящих окон описана в int4_llm.evaluation.perplexity; параметры
seq_len/stride по умолчанию — предложение для фиксации на этапе 6.
Артефакт: results/perplexity/baseline_ppl.csv (колонки зафиксированы
контрактом). --max-batches ограничивает число окон (smoke, CSV не пишет).
"""

import argparse
import csv
import os
from datetime import datetime, timezone

import torch

from int4_llm.evaluation.environment import get_git_commit
from int4_llm.evaluation.perplexity import (DEFAULT_SEQ_LEN, DEFAULT_STRIDE,
                                            PPL_CSV_COLUMNS,
                                            compute_perplexity_sliding,
                                            load_wikitext_test_tokens)
from int4_llm.paths import HF_HOME_DIR, PERPLEXITY_RESULTS_DIR

OUTPUT_PATH = PERPLEXITY_RESULTS_DIR / "baseline_ppl.csv"


def main() -> None:
    os.environ["HF_HOME"] = str(HF_HOME_DIR)

    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from int4_llm.paths import CONFIGS_DIR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-batches", type=int, default=None,
                        help="ограничить число окон (smoke-проверка)")
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Нужна GPU для оценки perplexity")

    config = yaml.safe_load(
        (CONFIGS_DIR / "llama_3_2_1b.yaml").read_text(encoding="utf-8"))
    perplexity_config = config["perplexity"]
    model_id = config["model_id"]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16)
    model = model.to("cuda").eval()

    input_ids = load_wikitext_test_tokens(
        tokenizer, perplexity_config["dataset"],
        perplexity_config["dataset_config"], perplexity_config["split"])
    print(f"Токенов в сплите: {input_ids.numel()}")

    result = compute_perplexity_sliding(
        model, input_ids, seq_len=args.seq_len, stride=args.stride,
        max_batches=args.max_batches)
    partial = result["windows_used"] < result["windows_total"]
    print(f"Окон: {result['windows_used']}/{result['windows_total']}, "
          f"токенов засчитано: {result['total_tokens']}, "
          f"PPL: {result['perplexity']:.4f}"
          + (" (SMOKE, неполная оценка)" if partial else ""))

    if partial:
        print("SMOKE OK: CSV не перезаписывается")
        return

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "model_id": model_id,
        "dataset": perplexity_config["dataset"],
        "dataset_config": perplexity_config["dataset_config"],
        "split": perplexity_config["split"],
        "tokenizer_id": model_id,
        "sequence_length": args.seq_len,
        "stride": args.stride,
        "weight_dtype": "bfloat16",
        "quant_method": "none",
        "group_size": "",
        "quantized_layers": "none",
        "total_nll": f"{result['total_nll']:.6f}",
        "total_tokens": result["total_tokens"],
        "perplexity": f"{result['perplexity']:.6f}",
        "evaluation_time_seconds": f"{result['evaluation_time_seconds']:.3f}",
        "peak_gpu_memory_bytes": result["peak_gpu_memory_bytes"],
    }
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PPL_CSV_COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    print(f"Сохранено: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
