"""Тесты этапа 6: сборка CSV-строки perplexity и её связь с расчётом NLL."""

import math
from datetime import datetime
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from int4_llm.evaluation.perplexity import (PPL_CSV_COLUMNS, build_ppl_row,
                                            compute_perplexity_sliding)

TOY_VOCAB_SIZE = 16
TOY_HIDDEN_SIZE = 8
TOY_TOKENS = 8
TOY_SEED = 0


# Этап 6: общая сборка CSV-строки PPL для baseline и INT4.


def _ppl_meta(**overrides):
    meta = {
        "git_commit": "e0cdc88",
        "model_id": "unsloth/Llama-3.2-1B-Instruct",
        "dataset": "Salesforce/wikitext",
        "dataset_config": "wikitext-2-raw-v1",
        "split": "test",
        "tokenizer_id": "unsloth/Llama-3.2-1B-Instruct",
        "sequence_length": 1024,
        "stride": 512,
        "weight_dtype": "bfloat16",
        "quant_method": "none",
        "group_size": "",
        "quantized_layers": "none",
    }
    meta.update(overrides)
    return meta


def _ppl_result():
    nll, tokens = 730527.744263, 289075
    return {
        "total_nll": nll,
        "total_tokens": tokens,
        "perplexity": math.exp(nll / tokens),
        "windows_used": 565,
        "windows_total": 565,
        "evaluation_time_seconds": 12.616,
        "peak_gpu_memory_bytes": 4074784256,
    }


def test_build_ppl_row_baseline_full():
    row = build_ppl_row(_ppl_meta(), _ppl_result())
    assert list(row) == list(PPL_CSV_COLUMNS)
    assert row["total_nll"] == "730527.744263"
    assert row["total_tokens"] == 289075
    assert row["perplexity"] == f"{math.exp(730527.744263 / 289075):.6f}"
    assert row["quant_method"] == "none"
    assert row["group_size"] == ""
    assert row["quantized_layers"] == "none"
    assert row["evaluation_time_seconds"] == "12.616"
    datetime.fromisoformat(row["timestamp"])


def test_build_ppl_row_int4_full():
    meta = _ppl_meta(
        weight_dtype="int4_packed(int8+fp16 scales), activations bfloat16",
        quant_method="symmetric_per_group",
        group_size=128,
        quantized_layers="all_decoder_linear(112)",
    )
    row = build_ppl_row(meta, _ppl_result())
    assert list(row) == list(PPL_CSV_COLUMNS)
    assert row["quant_method"] == "symmetric_per_group"
    assert row["group_size"] == 128
    assert row["sequence_length"] == 1024
    assert row["quantized_layers"] == "all_decoder_linear(112)"


def test_build_ppl_row_rejects_unknown_meta_key():
    with pytest.raises(ValueError, match="extra"):
        build_ppl_row(_ppl_meta(extra="bad"), _ppl_result())


def test_build_ppl_row_rejects_missing_meta_key():
    meta = _ppl_meta()
    del meta["stride"]
    with pytest.raises(ValueError, match="stride"):
        build_ppl_row(meta, _ppl_result())


class ToyLM(nn.Module):
    """Минимальная causal LM с атрибутом `logits` — вход compute_perplexity_sliding."""

    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.proj(self.embedding(input_ids)))


@pytest.mark.gpu
def test_build_ppl_row_consumes_compute_output():
    torch.manual_seed(TOY_SEED)
    model = ToyLM(TOY_VOCAB_SIZE, TOY_HIDDEN_SIZE).to("cuda")
    input_ids = torch.randint(0, TOY_VOCAB_SIZE, (TOY_TOKENS,),
                              device="cpu")
    result = compute_perplexity_sliding(model, input_ids, seq_len=TOY_TOKENS,
                                        stride=TOY_TOKENS)
    assert result["windows_total"] == 1
    assert result["total_tokens"] == TOY_TOKENS - 1
    row = build_ppl_row(_ppl_meta(), result)
    assert list(row) == list(PPL_CSV_COLUMNS)
    assert row["total_tokens"] == TOY_TOKENS - 1


def test_build_ppl_row_rejects_missing_result_key():
    result = _ppl_result()
    del result["total_nll"]
    with pytest.raises(ValueError, match="total_nll"):
        build_ppl_row(_ppl_meta(), result)
