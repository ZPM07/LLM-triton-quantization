"""Baseline perplexity causal LM на WikiText-2: скользящие окна без двойного счёта.

Методика (предложение для фиксации на этапе 6): токены склеенного test-сплита
обрабатываются окнами длины seq_len со сдвигом stride; каждый токен (кроме
самого первого, у которого нет левого контекста) засчитывается ровно в одном
окне с наибольшим контекстом: в окне [start, start+seq_len) оцениваются токены
[max(next_unscored, start+1), end), где next_unscored — первый ещё не
оценённый токен. NLL накапливается в FP32, perplexity = exp(NLL / токенов).
"""

import math
import time
from collections.abc import Iterator

import torch
import torch.nn.functional as F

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


def load_wikitext_test_tokens(tokenizer, dataset_id: str,
                              dataset_config: str, split: str) -> torch.Tensor:
    """Возвращает 1D input_ids всего сплита: тексты склеиваются '\\n\\n', без спецтокенов."""
    from datasets import load_dataset

    dataset = load_dataset(dataset_id, dataset_config, split=split)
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
