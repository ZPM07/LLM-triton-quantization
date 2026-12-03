"""Сохранение/загрузка quantized checkpoint (этап 5, задача 6).

Checkpoint — torch-архив ``{format_version, metadata, config_dict,
state_dict}`` с payload из plain-типов (dict/list/str/int/tensor), поэтому
читается с ``weights_only=True`` — pickle-произвольных объектов в файле нет.
state_dict содержит packed/scales/bias квантованных слоёв и обычные тензоры
остальной модели (CPU-копии). Загрузка собирает skeleton-модель с QuantLinear
(``replace_target_linear_layers(quantize=False)``) и наполняет её
``load_state_dict(strict=True, assign=True)`` — повторной квантизации
исходной модели нет, а strict-режим не допускает расхождения ключей.
"""

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT_VERSION = 1


def save_quantized_model(model: nn.Module, path: Path,
                         metadata: dict[str, Any] | None = None) -> Path:
    """Пишет quantized checkpoint модели; возвращает путь."""
    config = getattr(model, "config", None)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "metadata": dict(metadata or {}),
        "config_dict": config.to_dict() if config is not None else None,
        "state_dict": {key: tensor.detach().cpu()
                       for key, tensor in model.state_dict().items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    logger.info(f"Quantized checkpoint сохранён: {path} "
                f"({path.stat().st_size} байт)")
    return path


def load_quantized_state(path: Path) -> dict[str, Any]:
    """Читает payload checkpoint'а; версия формата проверена."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    version = payload.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        message = (f"Неподдерживаемая версия quantized checkpoint: {version!r}, "
                   f"ожидается {CHECKPOINT_FORMAT_VERSION}")
        logger.error(message)
        raise ValueError(message)
    return payload


def load_into_model(model: nn.Module, payload: dict[str, Any], *,
                    device: str | torch.device = "cpu") -> None:
    """Заполняет skeleton-модель из payload; строгая проверка ключей и форм."""
    model.load_state_dict(payload["state_dict"], strict=True, assign=True)
    model.to(device)
    logger.info(f"Quantized checkpoint загружен в модель на {device}")


def load_quantized_model_from_config(path: Path, *, group_size: int,
                                     device: str = "cpu",
                                     ) -> tuple[nn.Module, dict[str, Any]]:
    """Собирает HF-модель по config_dict из checkpoint и грузит квантованные веса.

    Требуется transformers; конфиг берётся из самого checkpoint, повторная
    загрузка весов baseline не выполняется. Возвращает (model, payload).
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    from int4_llm.model.replace_layers import replace_target_linear_layers

    payload = load_quantized_state(path)
    if payload["config_dict"] is None:
        message = "В checkpoint нет config_dict для сборки модели"
        logger.error(message)
        raise ValueError(message)
    config = AutoConfig.for_model(**payload["config_dict"])
    model = AutoModelForCausalLM.from_config(
        config, torch_dtype=torch.bfloat16)
    replace_target_linear_layers(model, group_size=group_size, quantize=False)
    load_into_model(model, payload, device=device)
    return model, payload
