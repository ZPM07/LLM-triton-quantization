"""Программная инспекция nn.Linear-слоёв модели и выбор области квантизации.

Целевые слои: nn.Linear, вложенные в какой-либо nn.ModuleList (стек
декодер-блоков). Слои вне ModuleList (lm_head) и nn.Embedding в область
квантизации не входят; признак вычисляется по дереву модулей, а не по именам.
"""

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from torch import nn

MODEL_LAYERS_COLUMNS = (
    "layer_name",
    "module_type",
    "in_features",
    "out_features",
    "dtype",
    "device",
    "has_bias",
    "weight_bytes",
    "is_target_quantize",
)


@dataclass(frozen=True)
class LinearLayerInfo:
    layer_name: str
    module_type: str
    in_features: int
    out_features: int
    dtype: str
    device: str
    has_bias: bool
    weight_bytes: int
    is_target_quantize: bool


def discover_linear_layers(model: nn.Module) -> list[LinearLayerInfo]:
    """Возвращает все nn.Linear модели с программным признаком целевого слоя."""
    list_prefixes = tuple(
        f"{name}." for name, module in model.named_modules()
        if isinstance(module, nn.ModuleList)
    )
    layers = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        layers.append(LinearLayerInfo(
            layer_name=name,
            module_type=type(module).__name__,
            in_features=module.in_features,
            out_features=module.out_features,
            dtype=str(module.weight.dtype),
            device=str(module.weight.device),
            has_bias=module.bias is not None,
            weight_bytes=module.weight.numel() * module.weight.element_size(),
            is_target_quantize=is_inside_module_list(name, list_prefixes),
        ))
    return layers


def is_inside_module_list(layer_name: str, list_prefixes: tuple[str, ...]) -> bool:
    """True, если слой лежит внутри nn.ModuleList (стек трансформер-блоков)."""
    return layer_name.startswith(list_prefixes)


def save_model_layers_csv(layers: list[LinearLayerInfo], path: Path) -> Path:
    """Пишет model_layers.csv с колонками MODEL_LAYERS_COLUMNS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MODEL_LAYERS_COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        for layer in layers:
            row = asdict(layer)
            row["has_bias"] = int(row["has_bias"])
            row["is_target_quantize"] = int(row["is_target_quantize"])
            writer.writerow(row)
    return path
