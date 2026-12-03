"""Программная замена целевых ``nn.Linear`` модели на ``QuantLinear``.

Область замены определяет ``discover_linear_layers`` (признак по дереву
модулей: Linear внутри nn.ModuleList), а не имена слоёв — тот же источник
истины, что и ``results/model_layers.csv`` этапа 0. Модуль не зависит от
HF/transformers и работает с любым nn.Module.
"""

import logging
from dataclasses import dataclass

from torch import nn

from int4_llm.layers.quant_linear import QuantLinear
from int4_llm.model.inspect import discover_linear_layers

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReplaceStats:
    """Итог замены: имена слоёв и байты весов (учёт по фактическим тензорам)."""

    replaced_layers: tuple[str, ...]
    skipped_layers: tuple[str, ...]
    original_bytes: int
    quantized_bytes: int
    group_size: int = 128

    @property
    def compression_ratio(self) -> float:
        return self.original_bytes / self.quantized_bytes


def _linear_bytes(linear: nn.Linear) -> int:
    total = linear.weight.numel() * linear.weight.element_size()
    if linear.bias is not None:
        total += linear.bias.numel() * linear.bias.element_size()
    return total


def _quant_linear_bytes(layer: QuantLinear) -> int:
    total = (layer.packed_weight.numel() * layer.packed_weight.element_size()
             + layer.scales.numel() * layer.scales.element_size())
    if layer.bias is not None:
        total += layer.bias.numel() * layer.bias.element_size()
    return total


def replace_target_linear_layers(
        model: nn.Module, *, group_size: int = 128, quantize: bool = True,
        debug_keep_original: bool = False,
        tiling: dict | None = None) -> ReplaceStats:
    """Заменяет целевые Linear на QuantLinear; исходные модули удаляются из дерева.

    ``quantize=True`` квантует веса (CUDA-входы — Triton-упаковкой);
    ``quantize=False`` создаёт пустые skeleton-слои той же формы — для
    загрузки quantized checkpoint без квантизации. После замены ссылок на
    full-precision веса целевых слоёв в дереве не остаётся; исходные модули
    переводятся на meta-устройство, поэтому сохранённые вне дерева ссылки на
    них становятся непригодными.
    """
    layers = discover_linear_layers(model)
    if not any(info.is_target_quantize for info in layers):
        message = ("В модели нет nn.Linear внутри nn.ModuleList — "
                   "заменять нечего")
        logger.error(message)
        raise RuntimeError(message)
    replaced: list[str] = []
    skipped: list[str] = []
    original_bytes = 0
    quantized_bytes = 0
    for info in layers:
        parent_name, _, attribute = info.layer_name.rpartition(".")
        parent = (model if not parent_name
                  else model.get_submodule(parent_name))
        module = getattr(parent, attribute)
        if not info.is_target_quantize:
            skipped.append(info.layer_name)
            continue
        if quantize:
            replacement: nn.Module = QuantLinear.from_linear(
                module, group_size=group_size,
                debug_keep_original=debug_keep_original, tiling=tiling)
        else:
            replacement = QuantLinear(
                module.in_features, module.out_features,
                group_size=group_size, bias=module.bias is not None,
                dtype=module.weight.dtype, device=module.weight.device,
                tiling=tiling)
        original_bytes += _linear_bytes(module)
        quantized_bytes += _quant_linear_bytes(replacement)
        setattr(parent, attribute, replacement)
        replaced.append(info.layer_name)
        module.to("meta")  # освобождаем full-precision вес уже в этом цикле
    logger.info(f"Заменено слоёв: {len(replaced)}, пропущено: {len(skipped)}, "
                f"байты весов: {original_bytes} -> {quantized_bytes}")
    return ReplaceStats(replaced_layers=tuple(replaced),
                        skipped_layers=tuple(skipped),
                        original_bytes=original_bytes,
                        quantized_bytes=quantized_bytes,
                        group_size=group_size)
