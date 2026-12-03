"""Побитовая сверка Triton-квантизации с сохранённым checkpoint.

Квантует все целевые Linear базовой модели Triton-кернелом квантизации и
Triton-кернелом упаковки, сравнивает packed-веса и scales послойно с
сохранённым quantized checkpoint и пишет результат в
results/quantize_kernel/checkpoint_parity.csv. Назначение — доказать, что
CUDA-путь на кернеле даёт байт-в-байт те же веса, что в checkpoint, и прежние
замеры не требуют пересчёта. Выводит FAIL и завершается кодом 1 при
любом расхождении.
"""

import csv
import hashlib
import os
from datetime import datetime, timezone

from int4_llm.evaluation.environment import get_git_commit
from int4_llm.paths import (HF_HOME_DIR, QUANTIZED_CHECKPOINT_NAME,
                            QUANTIZED_MODELS_DIR, QUANTIZE_KERNEL_RESULTS_DIR)

os.environ["HF_HOME"] = str(HF_HOME_DIR)
# Офлайн до импорта transformers: huggingface_hub фиксирует флаг при импорте.
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from int4_llm.kernels.pack import pack_int8_triton
from int4_llm.kernels.quantize import quantize_weight_triton

CSV_FIELDS = [
    "timestamp", "git_commit", "model_id", "group_size", "layer",
    "kernel_packed_sha256", "kernel_scales_sha256",
    "packed_equal", "scales_equal",
]


def _sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def main() -> None:
    checkpoint_path = QUANTIZED_MODELS_DIR / QUANTIZED_CHECKPOINT_NAME
    if not checkpoint_path.exists():
        message = f"Checkpoint не найден: {checkpoint_path}"
        raise FileNotFoundError(message)
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    state = checkpoint["state_dict"]
    group_size = int(checkpoint["metadata"]["group_size"])
    model_id = str(checkpoint["metadata"]["model_id"])

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16).to("cuda").eval()
    modules = dict(model.named_modules())

    timestamp = datetime.now(timezone.utc).isoformat()
    rows: list[dict] = []
    aggregates = [hashlib.sha256(), hashlib.sha256()]
    mismatches = 0
    with torch.inference_mode():
        for packed_key in sorted(k for k in state if k.endswith(".packed_weight")):
            prefix = packed_key.removesuffix(".packed_weight")
            module = modules[prefix]
            if not isinstance(module, nn.Linear):
                message = f"Слой {prefix} не является nn.Linear в базовой модели"
                raise TypeError(message)
            q, scales = quantize_weight_triton(module.weight.detach(),
                                               group_size=group_size)
            packed = pack_int8_triton(q)
            packed_equal = bool(torch.equal(packed.cpu(), state[packed_key]))
            scales_equal = bool(torch.equal(
                scales.cpu(), state[f"{prefix}.scales"]))
            mismatches += not packed_equal
            mismatches += not scales_equal
            aggregates[0].update(packed.cpu().numpy().tobytes())
            aggregates[1].update(scales.cpu().numpy().tobytes())
            rows.append({
                "timestamp": timestamp, "git_commit": get_git_commit(),
                "model_id": model_id, "group_size": group_size,
                "layer": prefix,
                "kernel_packed_sha256": _sha256(packed),
                "kernel_scales_sha256": _sha256(scales),
                "packed_equal": packed_equal, "scales_equal": scales_equal,
            })

    output = QUANTIZE_KERNEL_RESULTS_DIR / "checkpoint_parity.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"проверено слоёв: {len(rows)}; расхождений: {mismatches}")
    print(f"сводный sha256 packed: {aggregates[0].hexdigest()}")
    print(f"сводный sha256 scales: {aggregates[1].hexdigest()}")
    print(f"результат: {output}")
    if mismatches:
        print("FAIL")
        raise SystemExit(1)
    print("PASS")


if __name__ == "__main__":
    main()
