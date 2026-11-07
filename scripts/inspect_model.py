"""Этап 0: загрузка модели, программная инспекция nn.Linear, smoke forward pass.

HF-кэш направляется в models/hf до импорта transformers. Первый запуск
скачивает веса (~2.5 ГБ). Артефакт: results/model_layers.csv.
"""

import os

import torch

from int4_llm.model.inspect import discover_linear_layers, save_model_layers_csv
from int4_llm.paths import CONFIGS_DIR, HF_HOME_DIR, RESULTS_DIR

CONFIG_PATH = CONFIGS_DIR / "llama_3_2_1b.yaml"


def main() -> None:
    import yaml

    os.environ["HF_HOME"] = str(HF_HOME_DIR)
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    model_id = config["model_id"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Модель: {model_id}, device: {device}, HF_HOME: {HF_HOME_DIR}")

    # Исходный dtype чекпоинта фиксируется до загрузки с явным torch_dtype.
    checkpoint_config = AutoConfig.from_pretrained(model_id)
    checkpoint_dtype = str(getattr(checkpoint_config, "dtype", None)
                           or getattr(checkpoint_config, "torch_dtype", "unknown"))

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16)
    model = model.to(device).eval()
    print(f"Исходный dtype чекпоинта: {checkpoint_dtype}")

    input_ids = tokenizer("Hello, world!", return_tensors="pt").input_ids.to(device)
    with torch.inference_mode():
        logits = model(input_ids).logits
    if not torch.isfinite(logits).all():
        raise RuntimeError("Smoke forward pass: в logits есть NaN/Inf")
    print(f"Smoke forward pass: OK, форма logits {tuple(logits.shape)}")

    layers = discover_linear_layers(model)
    csv_path = save_model_layers_csv(layers, RESULTS_DIR / "model_layers.csv")

    targets = [layer for layer in layers if layer.is_target_quantize]
    shapes: dict[tuple[int, int], int] = {}
    for layer in targets:
        key = (layer.out_features, layer.in_features)
        shapes[key] = shapes.get(key, 0) + 1
    print(f"Всего nn.Linear: {len(layers)}, целевых к квантизации: {len(targets)}")
    print(f"Уникальные формы (N, K) целевых слоёв: {sorted(shapes.items())}")
    print(f"Сохранено: {csv_path}")


if __name__ == "__main__":
    main()
