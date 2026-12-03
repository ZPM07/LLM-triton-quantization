"""CPU-тесты замены слоёв и quantized-checkpoint на синтетической модели.

Архитектура повторяет признак целевых слоёв (nn.Linear внутри nn.ModuleList),
lm_head-подобный слой — вне стека. Проверки: замена только целевых, отсутствие
full-precision весов после замены, честный учёт байт, save/load без
повторной квантизации и с strict-совпадением state_dict (ТЗ этап 5, задачи 2,
3, 6; критерии «все слои заменяются программно», «checkpoint загружается»).
"""

import pytest
import torch
from torch import nn

from int4_llm.layers.quant_linear import QuantLinear
from int4_llm.model.checkpoint import (CHECKPOINT_FORMAT_VERSION,
                                       load_quantized_state, load_into_model,
                                       save_quantized_model)
from int4_llm.model.replace_layers import replace_target_linear_layers

GROUP = 32


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(64, 64, bias=False)
        self.down_proj = nn.Linear(64, 32, bias=True)
        self.norm = nn.LayerNorm(64)


class TinyLM(nn.Module):
    def __init__(self, n_blocks=3):
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(n_blocks))
        self.lm_head = nn.Linear(64, 16, bias=False)  # вне ModuleList

    def forward(self, x):
        for block in self.blocks:
            x = block.norm(x + block.q_proj(x))
        return self.lm_head(x[..., :64])


def _quant_layer_names(model):
    return {name for name, module in model.named_modules()
            if isinstance(module, QuantLinear)}


def test_replaces_only_layers_inside_module_list():
    model = TinyLM()
    expected = {f"blocks.{i}.{proj}"
                for i in range(3) for proj in ("q_proj", "down_proj")}

    stats = replace_target_linear_layers(model, group_size=GROUP)

    assert set(stats.replaced_layers) == expected
    assert isinstance(model.blocks[0].q_proj, QuantLinear)
    assert isinstance(model.lm_head, nn.Linear)  # не целевой — не тронут
    assert stats.skipped_layers and "lm_head" in stats.skipped_layers


def test_replaced_model_forwards_without_nan():
    model = TinyLM()
    replace_target_linear_layers(model, group_size=GROUP)
    out = model(torch.randn(2, 4, 64))
    assert out.shape == (2, 4, 16) and torch.isfinite(out).all()


def test_memory_stats_match_tensor_bytes():
    model = TinyLM()
    before = sum(module.weight.numel() * module.weight.element_size()
                 + (module.bias.numel() * module.bias.element_size()
                    if module.bias is not None else 0)
                 for name, module in model.named_modules()
                 if isinstance(module, nn.Linear)
                 and name.startswith("blocks."))

    stats = replace_target_linear_layers(model, group_size=GROUP)

    after = sum(
        module.packed_weight.numel() * module.packed_weight.element_size()
        + module.scales.numel() * module.scales.element_size()
        + (module.bias.numel() * module.bias.element_size()
           if module.bias is not None else 0)
        for module in model.modules() if isinstance(module, QuantLinear))
    assert stats.original_bytes == before
    assert stats.quantized_bytes == after
    assert stats.quantized_bytes < stats.original_bytes
    assert stats.compression_ratio == pytest.approx(before / after, rel=1e-9)


def test_full_precision_weights_gone_after_replacement():
    model = TinyLM()
    stats = replace_target_linear_layers(model, group_size=GROUP)
    parameter_names = set(dict(model.named_parameters()))
    for name in stats.replaced_layers:
        assert f"{name}.weight" not in parameter_names
        assert f"{name}.packed_weight" not in parameter_names  # buffer'ы не params


def test_skeleton_mode_creates_empty_quant_layers():
    """quantize=False: пустые QuantLinear для загрузки checkpoint (без данных)."""
    model = TinyLM()
    stats = replace_target_linear_layers(model, group_size=GROUP,
                                         quantize=False)
    layer = model.blocks[0].q_proj
    assert set(stats.replaced_layers) == _quant_layer_names(model)
    assert layer.packed_weight.shape == (64, 32)
    assert tuple(layer.scales.shape) == (64, 2)


def test_checkpoint_roundtrip_bitwise_identical(tmp_path):
    model = TinyLM()
    replace_target_linear_layers(model, group_size=GROUP)
    x = torch.randn(2, 4, 64)
    logits_before = model(x).clone()

    path = save_quantized_model(model, tmp_path / "quant.pt",
                                metadata={"group_size": GROUP})
    payload = load_quantized_state(path)
    fresh = TinyLM()
    replace_target_linear_layers(fresh, group_size=payload["metadata"]["group_size"],
                                 quantize=False)
    load_into_model(fresh, payload)

    assert payload["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert torch.equal(fresh(x), logits_before)


def test_checkpoint_load_is_strict(tmp_path):
    model = TinyLM()
    replace_target_linear_layers(model, group_size=GROUP)
    payload = load_quantized_state(
        save_quantized_model(model, tmp_path / "quant.pt"))

    fresh = TinyLM()
    replace_target_linear_layers(fresh, group_size=GROUP, quantize=False)
    payload["state_dict"].pop("blocks.2.down_proj.packed_weight")

    with pytest.raises(RuntimeError):
        load_into_model(fresh, payload)


def test_checkpoint_contains_no_target_full_precision_weights(tmp_path):
    """В state_dict checkpoint'а нет ни одной целевой bf16 weight-матрицы."""
    model = TinyLM()
    replace_target_linear_layers(model, group_size=GROUP)
    payload = load_quantized_state(
        save_quantized_model(model, tmp_path / "quant.pt"))
    replaced = {f"blocks.{i}.{proj}"
                for i in range(3) for proj in ("q_proj", "down_proj")}
    for key, tensor in payload["state_dict"].items():
        head = key.rsplit(".", 1)[0]
        if head in replaced:
            assert key.split(".")[-1] in {"packed_weight", "scales", "bias"}
            assert tensor.is_cpu
