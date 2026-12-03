# INT4-квантизация весов Llama с Triton

Веса модели занимают значительную часть GPU-памяти при инференсе. В этом
проекте проверяем, сколько памяти можно сэкономить, если хранить веса линейных
слоёв `unsloth/Llama-3.2-1B-Instruct` в INT4, и как это влияет на задержку
матричного умножения и perplexity.

## Пайплайн

```mermaid
flowchart TB
    subgraph PREP["Подготовка весов"]
        direction TB
        W["Веса BF16"] --> Q["Симметричная квантизация<br/>группы по 128 вдоль K"]
        Q --> P["Два значения INT4 на байт"]
        Q --> S["Один коэффициент FP16 на группу"]
    end

    subgraph RUN["QuantLinear · инференс на GPU"]
        direction TB
        D["Распаковка блока и восстановление BF16"] --> G["BF16 tl.dot<br/>накопление в FP32"]
        X["Активации BF16"] --> G
        G --> Y["Выход линейного слоя"]
    end

    P --> D
    S --> D
```

1. **Подготовка весов.** `QuantLinear.from_linear` квантует и упаковывает
   веса, затем сохраняет `packed_weight` и групповые коэффициенты `scales`.
   На CUDA эти шаги выполняет Triton, на CPU — эталон на PyTorch.
2. **Инференс.** При каждом `forward` Triton распаковывает и восстанавливает
   очередной блок весов до BF16 внутри GEMM. Полная BF16-матрица весов в
   глобальной памяти GPU не создаётся. Это fused dequantization +
   BF16 `tl.dot` с накоплением в FP32.

`replace_target_linear_layers` заменяет 112 линейных проекций attention и
MLP внутри блоков декодера. Область определяется программно: целевой слой — `nn.Linear`, вложенный в `nn.ModuleList` стека декодер-блоков. `embed_tokens`, `lm_head` и нормализации сохраняют BF16.

## Результаты

| Метрика | BF16 | INT4, группа 128 | Изменение |
|---|---:|---:|---|
| Память весов целевых слоёв | 1 946 157 056 Б | 501 743 616 Б | Сжатие ×3,88 с учётом `scales` |
| Пик выделенной PyTorch GPU-памяти при оценке PPL | 3,79 ГБ | 2,34 ГБ | −38,1% |
| Perplexity на WikiText-2, 289 075 токенов | 12,517427 | 16,248415 | +29,8% |
| Ускорение GEMM относительно BF16 (выше 1 — быстрее) | 1,00× | 0,41–0,82× | INT4 медленнее на всех измеренных формах |

Задержку GEMM измеряли на четырёх формах проекций Llama, для
`M = 128, 512, 2048` (M — число токенов за один forward), с прогревом, CUDA
events и отдельным подбором тайлинга.
Время подготовки весов измеряли отдельно. Эти замеры характеризуют операции
GEMM. Следующий эксперимент для инференса — замерить время до первого
токена и токены/с при декодировании. Вклад распаковки и деквантизации в
задержку можно проверить профилированием кернела.

Для PPL использовали тестовый сплит `Salesforce/wikitext`
(`wikitext-2-raw-v1`), корпус текстов из статей Википедии. Ревизия датасета
закреплена в [конфигурации](configs/llama_3_2_1b.yaml). Обе модели оценивали одним
кодом на окнах длиной 1024 со сдвигом 512. Каждый токен, кроме первого,
учитывается в PPL один раз. Perplexity характеризует предсказание следующего
токена на этом корпусе. Для оценки качества ответов instruct-модели нужны
отдельные эксперименты.

Графики: [задержка](results/gemm/latency.png) ·
[ускорение](results/gemm/speedup.png) ·
[память весов](results/gemm/weight_memory.png) ·
[perplexity](results/perplexity/ppl_comparison.png).

## Воспроизведение

### Окружение

Из корня репозитория, с Python 3.12 и `uv`:

```bash
uv sync --locked
uv run --locked pytest tests -m "not gpu"
```

Для GPU-проверок и экспериментов нужна свободная NVIDIA GPU с поддержкой
CUDA и BF16. На стенде было две RTX 4090 по 24 ГБ. Каждый прогон использовал
одно устройство. Версии на стенде: драйвер 580.105.08, Python 3.12, PyTorch 2.15.0+cu132 (CUDA из wheels torch), Triton 3.9.0. Снимки окружения лежат в [`results/environment/`](results/environment/).

### Первый запуск и smoke

Для первого запуска нужен доступ к Hugging Face. Если в оболочке включены
`HF_HUB_OFFLINE` или `HF_DATASETS_OFFLINE`, отключите их перед загрузкой.
Скрипт инспекции скачивает модель и токенизатор в `models/hf`, проверяет
короткий forward и записывает `results/model_layers.csv`. Модель и
токенизатор сейчас загружаются по идентификатору без закреплённой ревизии.

```bash
nvidia-smi
uv run --locked python scripts/inspect_model.py
uv run --locked python scripts/run_experiments.py --smoke
```

Успешная инспекция на использованной версии модели находит 112 целевых
слоёв. Smoke проверяет короткие GEMM-замеры, квантизацию с загрузкой
checkpoint и PPL на двух окнах в каждом режиме. При первом запуске скрипт
оценки PPL скачивает датасет. Квантизация всегда загружает исходную модель
офлайн, поэтому кэш модели нужно заполнить скриптом инспекции до запуска
smoke.

Smoke сам пропускает инспекцию и запись в `results/`, но сохраняет checkpoint
в `models/checkpoints/llama_3_2_1b_int4_g128.pt`, заменяя файл по этому пути.
Для просмотра существующих измерений достаточно открыть графики или
[HTML-презентацию](docs/presentation_v2.html). Для GPU-тестов на свободном
устройстве используйте
`uv run --locked pytest tests`.

### Полный прогон

После smoke и проверки свободной GPU запустите:

```bash
uv run --locked python scripts/run_experiments.py
```

Оркестратор запускает шаги из таблицы последовательно. Полный запуск
перезаписывает одноимённые CSV, JSON и PNG в `results/` и checkpoint в
`models/checkpoints/`. Чтобы сохранить исходные измерения, используйте
отдельную копию репозитория.

| Шаг | Скрипт в `scripts/` | Результат |
|---|---|---|
| Инспекция Llama | `inspect_model.py` | `results/model_layers.csv` |
| BF16 baseline | `benchmark_gemm.py` | агрегаты и сырые замеры в `results/benchmarks/` |
| Сравнение GEMM | `benchmark_int4_gemm.py` | времена, тайлинг, latency и speedup в `results/gemm/` |
| Квантизация модели | `quantize_llama.py` | checkpoint и метрики в `results/quantization/` |
| Оценка качества | `evaluate_ppl.py --model baseline` и `evaluate_ppl.py --model int4` | два CSV в `results/perplexity/` |
| Графики из сохранённых CSV | `make_plots.py` | PNG памяти и PPL, GPU не требуется |

Каждый шаг можно вызвать отдельно через `uv run --locked python scripts/…`.
Скрипт PPL собирает обе версии из исходной BF16-модели. В варианте INT4
веса подготавливаются эталоном на CPU, а GEMM выполняется Triton на GPU.
Побитовый паритет CUDA-подготовки с эталоном проверен на всех 112 слоях.
[Отчёт по кернелу квантизации](reports/task_reports/triton_quantize_kernel_report.md).

В сохранённых CSV встречается суффикс `-dirty`: замеры записаны в момент,
когда рабочее дерево содержало незакоммиченные изменения. Оркестратор
целиком проверяли в smoke-режиме, а полные измерения запускали отдельными
шагами. [Отчёт этапа 7](reports/task_reports/stage_7_report.md).

## Точки входа в код

| Что посмотреть | Где |
|---|---|
| Квантизация RTN с группировкой вдоль K | [Эталон PyTorch](src/int4_llm/quantization/reference.py) · [CUDA-путь Triton](src/int4_llm/kernels/quantize.py) |
| Упаковка двух INT4 в байт или восьми в INT32 | [Эталон PyTorch](src/int4_llm/quantization/pack.py) · [CUDA-путь Triton](src/int4_llm/kernels/pack.py) |
| GEMM с распаковкой и деквантизацией внутри кернела | [`int4_gemm` и эталон](src/int4_llm/kernels/int4_gemm.py) |
| Замена слоёв и загрузка checkpoint | [`QuantLinear`](src/int4_llm/layers/quant_linear.py) · [Замена слоёв](src/int4_llm/model/replace_layers.py) · [Checkpoint](src/int4_llm/model/checkpoint.py) |
| Оценка perplexity | [Скользящие окна и подсчёт токенов](src/int4_llm/evaluation/perplexity.py) |

Основные параметры эксперимента записаны в
[`configs/llama_3_2_1b.yaml`](configs/llama_3_2_1b.yaml).
`quantize_llama.py` и INT4 GEMM-бенчмарк задают размер группы 128 в коде.
Подробности реализации и проверок по этапам собраны в
[`reports/task_reports/`](reports/task_reports/).

## Известные проблемы

- Triton INT4 GEMM медленнее BF16 cuBLAS на всех замеренных формах.
  Отношение задержки BF16 к задержке INT4 составляет 0,41–0,82.
- При RTN-квантизации без коррекции ошибок perplexity на WikiText-2 выросла
  на 29,8%. Методы коррекции ошибок, такие как AWQ и GPTQ, в эксперименте
  не оценивались.
- `QuantLinear` предназначен для инференса. Поддержка backward и обучения
  с квантизованными весами отсутствует.
- `mypy` в проекте не настроен. `ruff format --check .` отмечает существующие
  расхождения в форматировании Python-файлов.
- Частоты и лимиты мощности GPU зафиксированы перед бенчмарком. Динамику
  частот и мощности во время замеров не записывали.
  [Снимок окружения](results/environment/environment_stage4.txt).
