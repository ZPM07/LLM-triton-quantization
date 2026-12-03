"""CPU/GPU-тесты компонентов Этапа 0: конфиг, инспекция слоёв, схемы CSV, план окон PPL."""

import csv

import pytest
import torch
from torch import nn

from int4_llm.evaluation.benchmark import (BENCHMARK_CSV_COLUMNS, DEFAULT_WARMUP_ITERS,
                                           benchmark_gemm_bf16)
from int4_llm.evaluation.environment import (SNAPSHOT_KEYS, collect_environment_info,
                                             get_git_commit)
from int4_llm.evaluation.perplexity import (PPL_CSV_COLUMNS, iter_scored_tokens,
                                            plan_ppl_windows)
from int4_llm.model.inspect import (MODEL_LAYERS_COLUMNS, LinearLayerInfo,
                                    discover_linear_layers, save_model_layers_csv)
from int4_llm.paths import CONFIGS_DIR

CONFIG_PATH = CONFIGS_DIR / "llama_3_2_1b.yaml"

# Ожидаемые схемы CSV дословно повторяют фиксации технического контракта.
EXPECTED_BENCHMARK_COLUMNS = (
    "timestamp", "git_commit", "gpu_name", "torch_version", "triton_version",
    "dtype", "method", "layer_name", "M", "N", "K", "group_size", "packing",
    "warmup_iters", "measurement_iters", "median_ms", "mean_ms", "std_ms",
    "p95_ms", "tokens_per_second", "speedup", "weight_bytes", "scale_bytes",
    "total_quant_bytes",
)
EXPECTED_PPL_COLUMNS = (
    "timestamp", "git_commit", "model_id", "dataset", "dataset_config", "split",
    "tokenizer_id", "sequence_length", "stride", "weight_dtype", "quant_method",
    "group_size", "quantized_layers", "total_nll", "total_tokens", "perplexity",
    "evaluation_time_seconds", "peak_gpu_memory_bytes",
)

TOY_IN_FEATURES = 4
TOY_OUT_FEATURES = 4
TOY_BLOCK_COUNT = 3


def test_config_pinned_values():
    import yaml

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert config["model_id"] == "unsloth/Llama-3.2-1B-Instruct"
    assert config["quantization"]["group_size"] == 128
    assert config["quantization"]["scale_compute_dtype"] == "float32"
    assert config["quantization"]["scale_store_dtype"] == "float16"
    assert config["gemm"]["m_values"] == [128, 512, 2048]
    assert config["gemm"]["reference_tolerance"] == {"rtol": 0.02, "atol": 0.02}
    assert config["perplexity"]["dataset"] == "Salesforce/wikitext"
    assert config["perplexity"]["dataset_config"] == "wikitext-2-raw-v1"
    assert config["perplexity"]["split"] == "test"
    assert config["perplexity"]["sequence_length"] == 1024
    assert config["perplexity"]["stride"] == 512


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(TOY_IN_FEATURES, TOY_OUT_FEATURES)
        self.k_proj = nn.Linear(TOY_IN_FEATURES, TOY_IN_FEATURES // 2)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(8, TOY_IN_FEATURES)
        self.layers = nn.ModuleList(ToyBlock() for _ in range(TOY_BLOCK_COUNT))
        self.norm = nn.LayerNorm(TOY_IN_FEATURES)
        self.lm_head = nn.Linear(TOY_IN_FEATURES, 8, bias=False)


def test_discover_selects_linear_inside_module_list():
    layers = discover_linear_layers(ToyModel())
    names = {layer.layer_name for layer in layers}
    assert len(layers) == TOY_BLOCK_COUNT * 2 + 1
    assert "lm_head" in names and "embed_tokens" not in names
    for layer in layers:
        expected = layer.layer_name.startswith("layers.")
        assert layer.is_target_quantize == expected


def test_discover_collects_layer_attributes():
    layers = {layer.layer_name: layer for layer in discover_linear_layers(ToyModel())}
    layer = layers["layers.0.k_proj"]
    assert layer.module_type == "Linear"
    assert (layer.in_features, layer.out_features) == (TOY_IN_FEATURES, TOY_IN_FEATURES // 2)
    assert layer.has_bias is True
    assert layer.weight_bytes == TOY_IN_FEATURES * (TOY_IN_FEATURES // 2) * 4
    assert layers["lm_head"].has_bias is False


def test_save_model_layers_csv_schema(tmp_path):
    layers = discover_linear_layers(ToyModel())
    path = save_model_layers_csv(layers, tmp_path / "model_layers.csv")
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == MODEL_LAYERS_COLUMNS
        rows = list(reader)
    assert len(rows) == len(layers)
    assert rows[0]["is_target_quantize"] in ("0", "1")


def test_csv_schemas_match_contract():
    assert EXPECTED_BENCHMARK_COLUMNS == BENCHMARK_CSV_COLUMNS
    assert EXPECTED_PPL_COLUMNS == PPL_CSV_COLUMNS


@pytest.mark.parametrize(("n_tokens", "seq_len", "stride"), [
    (2, 4, 2),
    (5, 4, 2),
    (4, 4, 4),
    (11, 4, 2),
    (100, 100, 50),
    (1000, 1024, 512),
])
def test_plan_ppl_windows_covers_each_token_once(n_tokens, seq_len, stride):
    windows = plan_ppl_windows(n_tokens, seq_len, stride)
    scored = sorted(iter_scored_tokens(windows))
    assert scored == list(range(1, n_tokens))
    for start, lo, hi in windows:
        assert start < lo <= hi <= start + seq_len


def test_collect_environment_info_without_triton_smoke():
    info = collect_environment_info(include_triton_smoke=False)
    assert tuple(info) == SNAPSHOT_KEYS
    assert info["triton_smoke"] == "NOT RUN"
    assert info["torch_version"] == torch.__version__


def test_get_git_commit_nonempty():
    assert isinstance(get_git_commit(), str)


def test_linear_layer_info_fields():
    fields = LinearLayerInfo.__dataclass_fields__
    assert {"layer_name", "in_features", "is_target_quantize"} <= set(fields)


SMALL_M, SMALL_N, SMALL_K = 32, 64, 64


@pytest.mark.gpu
def test_benchmark_gemm_bf16_small_matrix():
    result = benchmark_gemm_bf16(SMALL_M, SMALL_N, SMALL_K,
                                 warmup_iters=DEFAULT_WARMUP_ITERS,
                                 measurement_iters=5)
    for key in ("median_ms", "mean_ms", "p95_ms"):
        assert result[key] > 0
    assert len(result["times_ms"]) == 5
    assert result["weight_bytes"] == SMALL_N * SMALL_K * 2
