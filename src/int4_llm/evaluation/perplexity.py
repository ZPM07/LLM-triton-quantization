"""Baseline perplexity causal LM на WikiText-2: скользящие окна без двойного счёта.

Методика (зафиксирована на этапе 6, seq_len=1024 и stride=512 в
configs/llama_3_2_1b.yaml): токены склеенного test-сплита
обрабатываются окнами длины seq_len со сдвигом stride; каждый токен (кроме
самого первого, у которого нет левого контекста) засчитывается ровно в одном
окне с наибольшим контекстом: в окне [start, start+seq_len) оцениваются токены
[max(next_unscored, start+1), end), где next_unscored — первый ещё не
оценённый токен. NLL накапливается в FP32, perplexity = exp(NLL / токенов).
"""

import logging
import math
import time
from collections.abc import Iterator, Mapping
from datetime import datetime, timezone

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Колонки CSV perplexity зафиксированы техническим контрактом проекта.
PPL_CSV_COLUMNS = (
    "timestamp",
    "git_commit",
    "model_id",
    "dataset",
    "dataset_config",
    "split",
    "tokenizer_id",
    "sequence_length",
    "stride",
    "weight_dtype",
    "quant_method",
    "group_size",
    "quantized_layers",
    "total_nll",
    "total_tokens",
    "perplexity",
    "evaluation_time_seconds",
    "peak_gpu_memory_bytes",
)

DEFAULT_SEQ_LEN = 1024
DEFAULT_STRIDE = 512


# Колонки результата заполняет compute_perplexity_sliding, метаданные — прогон;
# PPL_META_KEYS — остальные колонки контракта в его порядке.
_PPL_RESULT_KEYS = (
    "total_nll",
    "total_tokens",
    "perplexity",
    "evaluation_time_seconds",
    "peak_gpu_memory_bytes",
)
PPL_META_KEYS = tuple(
    column
    for column in PPL_CSV_COLUMNS
    if column not in ("timestamp", *_PPL_RESULT_KEYS))


def build_ppl_row(meta: Mapping[str, object],
                  result: Mapping[str, float]) -> dict:
    """Собирает CSV-строку PPL: метаданные прогона + вывод compute_perplexity_sliding."""
    problems = []
    missing = sorted(set(PPL_META_KEYS) - set(meta))
    extra = sorted(set(meta) - set(PPL_META_KEYS))
    if missing:
        problems.append(f"в метаданных не хватает: {', '.join(missing)}")
    if extra:
        problems.append(f"в метаданных лишние: {', '.join(extra)}")
    # result — вывод продюсера, его диагностические ключи допустимы;
    # проверяем только наличие обязательных колонок.
    missing_result = sorted(set(_PPL_RESULT_KEYS) - set(result))
    if missing_result:
        problems.append(f"в результате не хватает: {', '.join(missing_result)}")
    if problems:
        message = "; ".join(problems)
        logger.error(message)
        raise ValueError(f"build_ppl_row: {message}")
    row = {"timestamp": datetime.now(timezone.utc).isoformat()}
    row.update({key: meta[key] for key in PPL_META_KEYS})
    row.update(
        {
            "total_nll": f"{result['total_nll']:.6f}",
            "total_tokens": result["total_tokens"],
            "perplexity": f"{result['perplexity']:.6f}",
            "evaluation_time_seconds": f"{result['evaluation_time_seconds']:.3f}",
            "peak_gpu_memory_bytes": result["peak_gpu_memory_bytes"],
        }
    )
    return row


def load_wikitext_test_tokens(tokenizer, dataset_id: str,
                              dataset_config: str, split: str,
                              revision: str | None = None) -> torch.Tensor:
    """Возвращает 1D input_ids всего сплита: тексты склеиваются '\\n\\n', без спецтокенов."""
    from datasets import load_dataset

    # revision пинит версию хаба — воспроизводимость на машине без кэша.
    dataset = load_dataset(dataset_id, dataset_config, split=split,
                           revision=revision)
    text = "\n\n".join(dataset["text"])
    encoded = tokenizer(text, add_special_tokens=False, return_tensors="pt")
    return encoded["input_ids"][0]


def plan_ppl_windows(n_tokens: int, seq_len: int,
                     stride: int) -> list[tuple[int, int, int]]:
    """План окон: список (start, lo, hi); в окне [start, ...) оцениваются токены [lo, hi)."""
    windows = []
    next_unscored = 1
    start = 0
    while start < n_tokens - 1:
        end = min(start + seq_len, n_tokens)
        lo = max(next_unscored, start + 1)
        if lo < end:
            windows.append((start, lo, end))
        next_unscored = max(next_unscored, end)
        if end == n_tokens:
            break
        start += stride
    return windows


def iter_scored_tokens(windows: list[tuple[int, int, int]]) -> Iterator[int]:
    """Глобальные индексы всех оцениваемых токенов плана (для проверки покрытия)."""
    for _, lo, hi in windows:
        yield from range(lo, hi)


def compute_perplexity_sliding(model, input_ids: torch.Tensor,
                               seq_len: int = DEFAULT_SEQ_LEN,
                               stride: int = DEFAULT_STRIDE,
                               max_batches: int | None = None,
                               device: str = "cuda") -> dict:
    """Считает perplexity по плану plan_ppl_windows; max_batches ограничивает окна (smoke).

    Возвращает total_nll, total_tokens, perplexity, windows_used, windows_total,
    evaluation_time_seconds, peak_gpu_memory_bytes.
    """
    n_tokens = input_ids.numel()
    windows = plan_ppl_windows(n_tokens, seq_len, stride)
    windows_total = len(windows)
    if max_batches is not None:
        windows = windows[:max_batches]

    was_training = model.training
    model.eval()
    model.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.perf_counter()

    total_nll = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for start, lo, hi in windows:
            window = input_ids[start:hi].unsqueeze(0).to(device)
            logits = model(window).logits[0].float()
            j_lo = lo - start - 1
            j_hi = hi - start - 1
            loss = F.cross_entropy(logits[j_lo:j_hi], window[0, j_lo + 1:j_hi + 1],
                                   reduction="sum")
            total_nll += float(loss.item())
            total_tokens += j_hi - j_lo

    elapsed = time.perf_counter() - start_time
    if was_training:
        model.train()

    perplexity = math.exp(total_nll / total_tokens) if total_tokens else float("nan")
    return {
        "total_nll": total_nll,
        "total_tokens": total_tokens,
        "perplexity": perplexity,
        "windows_used": len(windows),
        "windows_total": windows_total,
        "evaluation_time_seconds": elapsed,
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
    }
