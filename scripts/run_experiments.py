"""Полный прогон эксперимента проекта одной командой (порядок этапов 0-6).

Инспекция модели → baseline/INT4 GEMM-бенчмарки (графики latency/speedup
пишет сам бенчмарк) → квантизация и замена слоёв → PPL baseline и INT4 →
итоговые графики. --smoke: шаги укороченными режимами без записи
артефактов в results/ (checkpoint пишется в models/), инспекция модели и
итоговые графики пропускаются. Перед полным прогоном
GPU должна быть свободна (nvidia-smi --query-compute-apps).
"""

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent


def build_steps(smoke: bool) -> list[list[str]]:
    """Команды шагов прогона в фиксированном порядке этапов ТЗ.

    В smoke-режиме инспекция модели не входит: её артефакт
    results/model_layers.csv уже в репозитории, а повторная запись
    противоречила бы обещанию не трогать артефакты.
    """
    short = ["--smoke"] if smoke else []
    steps = []
    if not smoke:
        steps.append(["inspect_model.py"])
    steps += [
        ["benchmark_gemm.py", *short],
        ["benchmark_int4_gemm.py", *short],
        ["quantize_llama.py", *short],
        ["evaluate_ppl.py", "--model", "baseline",
         *(["--max-batches", "2"] if smoke else [])],
        ["evaluate_ppl.py", "--model", "int4",
         *(["--max-batches", "2"] if smoke else [])],
    ]
    if not smoke:
        steps.append(["make_plots.py"])
    return [[sys.executable, str(SCRIPTS_DIR / step[0]), *step[1:]]
            for step in steps]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="укороченные режимы без записи артефактов в results/")
    args = parser.parse_args()

    steps = build_steps(args.smoke)
    for index, command in enumerate(steps, start=1):
        label = Path(command[1]).name
        print(f"[{index}/{len(steps)}] {label} {' '.join(command[2:])}")
        subprocess.run(command, check=True)
    print("Прогон завершён")


if __name__ == "__main__":
    main()
