# LLM-triton-quantization (int4-llm)

Собственная квантизация весов LLM в signed INT4 (симметричная per-group,
group size 128 вдоль K), упаковка двух INT4 в INT8-байт и восьми INT4 в
INT32-слово, и Triton GEMM `Y = X @ Ŵᵀ` для BF16-активаций: кернел загружает
packed INT4, извлекает nibble со sign extension, применяет групповые scales,
восстанавливает BF16 и считает `tl.dot` — без полного распакованного тензора
весов в глобальной памяти. Квантизованные слои интегрируются в
`unsloth/Llama-3.2-1B-Instruct`; сравниваются latency, память и perplexity
на WikiText-2 с BF16 baseline.

## Схема

```text
квантизация (эталон FP32)          упаковка                       GEMM (Triton)
W [N,K] BF16          scales FP16  2 INT4 -> 1 INT8-байт          x [M,K] BF16
  | группы по 128 вдоль K  ->      (чётный индекс - младший       packed_w int8 [N,K/2]
  | s = amax/7 (FP32->FP16)         nibble); 8 INT4 -> 1          scales [N,K/128]
  v                                INT32-слово                      |
Q = clip(round(W/s),-8,7)   +      Q int4 -> packed  ----------------+ кернел: unpack
int8 [-8,7]                         (row-major, хвост - нули)          +sign-ext, *scale,
                                                                        BF16, tl.dot FP32-acc
                                                                        -> y [M,N]
```

Готовый слой: `QuantLinear` хранит packed-веса и scales, forward считает
Triton-кернелом; замена слоёв модели — `replace_target_linear_layers`.

## Установка

```bash
uv sync
```

Python 3.12, менеджер — uv. Требуется NVIDIA GPU (CUDA) для кернелов,
интеграции и бенчмарков; reference-квантизация и packing работают на CPU.

## Аппаратное и программное окружение

Замеры выполнены на: 2x NVIDIA GeForce RTX 4090 24 ГБ (драйвер 580.105.08),
Python 3.12, torch 2.15.0+cu132, triton 3.9.0, CUDA из wheels torch.
Снимки окружения ключевых прогонов — `results/environment/`
(+ `environment_stage4.txt` с clock/power перед бенчмарком); в CSV
бенчмарков — git commit и версии torch/triton замера, в PPL и
квантизационных CSV — git commit.

## Модель и датасет

Модель `unsloth/Llama-3.2-1B-Instruct` и датасет `Salesforce/wikitext`
(конфиг `wikitext-2-raw-v1`, test, ревизия хаба запинена в конфиге)
кешируются в `models/hf` — скрипты выставляют `HF_HOME` автоматически,
повторные прогоны работают офлайн (`HF_HUB_OFFLINE=1`). Ключевые параметры
эксперимента — в `configs/llama_3_2_1b.yaml`.

## Тесты

```bash
uv run pytest tests -m "not gpu"   # CPU-тесты
uv run pytest tests                # полные тесты (нужна свободная GPU)
```

## Прогон экспериментов

```bash
uv run python scripts/run_experiments.py            # весь пайплайн этапов 0-6
uv run python scripts/run_experiments.py --smoke    # укороченные режимы, артефакты не пишет

uv run python scripts/inspect_model.py              # инспекция Linear-слоёв
uv run python scripts/benchmark_gemm.py             # baseline BF16 GEMM
uv run python scripts/benchmark_int4_gemm.py        # INT4-бенчмарк + latency/speedup
uv run python scripts/quantize_llama.py             # замена слоёв + checkpoint
uv run python scripts/evaluate_ppl.py --model baseline
uv run python scripts/evaluate_ppl.py --model int4
uv run python scripts/make_plots.py                 # графики ТЗ из сохранённых CSV
```

Тяжёлые прогоны — только на свободной GPU (`nvidia-smi
--query-compute-apps` пуст). В `--smoke` шаги идут укороченными режимами
(`--smoke` / `--max-batches 2`) и не пишут артефакты в `results/`; инспекция модели и итоговые
графики в smoke пропускаются (артефакт `results/model_layers.csv` уже в
репозитории).

## Квантизуемые слои

Все `nn.Linear` внутри трансформер-блоков (attention и MLP проекции).
Область определяется программно: целевой слой — `nn.Linear`, вложенный в
`nn.ModuleList` стека декодер-блоков. `embed_tokens` и `lm_head` не
квантизуются.

## Состояние

Все этапы технического задания (0-7) выполнены: окружение и baseline,
reference-квантизация, packing, Triton INT4 GEMM, бенчмарк и память,
QuantLinear и замена слоёв Llama, perplexity baseline против INT4,
финальная документация (этот README, графики из CSV, презентация
`docs/presentation.html`). Артефакты измерений — `results/`, отчёты по
этапам — `reports/task_reports/stage_<N>_report.md`, порядок работ и
критерии приёмки — `docs/PLAN.md`.

## Сводка результатов

| Метрика | BF16 | INT4 (G128) | Изменение |
|---|---|---|---|
| Latency GEMM (слои Llama, M=128/512/2048) | cuBLAS | Triton fused | INT4 медленнее: speedup 0,41-0,82, растёт с M |
| Память целевых слоёв весов | 1 946 157 056 Б | 501 743 616 Б | сжатие x3,88 |
| PPL WikiText-2 (test, 289 075 токенов) | 12,517427 | 16,248415 | +3,730988 (+29,8%) |
| Пик VRAM при оценке PPL | 3,79 ГБ | 2,34 ГБ | -38,1% |

Графики (генерируются скриптами из CSV, не вручную): `latency.png` и
`speedup.png` — этап 4 (`benchmark_int4_gemm.py`), `weight_memory.png` и
`ppl_comparison.png` — `scripts/make_plots.py`.

Ограничения методики: GEMM — fused dequantization + BF16 `tl.dot` с
FP32-аккумуляцией, а не native INT4 Tensor Core GEMM (фиксация ТЗ);
квантизация — RTN без компенсации ошибок; PPL Instruct-модели на
WikiText-2 — внутренний ориентир методики сравнения, а не абсолютная
мера качества модели; `lm_head`, эмбеддинги и нормы остаются в BF16.

## Reference-квантизация (этап 1)

Симметричная per-group: `amax` и `scale` считаются в FP32, `scale`
хранится в FP16, группа — 128 элементов вдоль K. `Q = clip(round(W/s),
-8, 7)` c округлением `torch.round` (round-half-to-even), `Q` в `int8`.
При `amax = 0` scale равен 1 и все `Q = 0`. Из-за деления amax на 7
формула не порождает значение `-8`, хотя формат хранения signed INT4
его допускает.

Та же формула реализована Triton-кернелом
(`int4_llm.kernels.quantize.quantize_weight_triton`): он побитово
совпадает с reference (деление `div.rn.f32`, округление `rint`,
fp32→fp16 приведение scales — средствами PyTorch) и используется
в CUDA-пути `QuantLinear.from_linear`; побитовый паритет проверен на
всех 112 слоях модели сверкой хешей с checkpoint этапа 5
(`scripts/verify_quantize_parity.py`).

## Упаковка INT4 (этап 2)

Nibble элемента: `u = Q & 0xF` (two's complement). Единый layout для
reference (`int4_llm.quantization.pack`), Triton-кернелов
(`int4_llm.kernels.pack`) и тестов:

- INT8 (основной): packed `[N, ceil(K/2)]` (`torch.int8`), два INT4 на
  байт; элемент с чётным индексом — младший nibble:
  `P[j] = u[2j] | (u[2j+1] << 4)`.
- INT32 (дополнительный): packed `[N, ceil(K/8)]` (`torch.int32`), восемь
  INT4 на слово; элемент с меньшим индексом — младший nibble.
- Упаковка независима по строкам вдоль K, packed-тензоры row-major
  contiguous (stride строки = packed_k). Если K не кратно 2/8, хвост
  строки дополняется нулевыми nibble'ами; распаковке нужен логический K,
  чтобы отбросить padding.
- Распаковка со sign extension: `u < 8 -> u`, `u >= 8 -> u - 16`.
- Значения `Q` вне `[-8, 7]` отбраковываются на входе pack.

Учёт памяти (packed + scales + padding-нибблы) —
`int4_llm.evaluation.memory.packing_memory_stats`; таблица по формам
слоёв Llama и edge-формам — `results/packing/memory_table.csv`.

## Triton INT4 GEMM (этап 3)

`int4_llm.kernels.int4_gemm.int4_gemm(x, packed_w, scales, n, k,
group_size=128)` считает `y[M, N] = x[M, K] @ dequant(W_q).T` без создания
полного dequantized W в global memory (fused dequantization + BF16
`tl.dot` с FP32-аккумуляцией, не native INT4 Tensor Core GEMM). Кернел
загружает блоки packed-весов, извлекает signed INT4 со знаком
расширением, умножает на scale своей строки и своей группы K, приводит к
BF16. `int4_gemm_reference` — эталон корректности для сверки: unpack,
dequantize, явное округление восстановленного веса к BF16 (семантика
операндов как в кернеле) и FP32-матму. `int4_gemm_fp32_diagnostic` —
отдельный диагностический FP32-reference без BF16-округления веса (для
анализа ошибок квантизации, не для сверки с допуском).

Параметры тайлинга `block_m`/`block_n`/`block_k` (степени двойки >= 16,
по умолчанию 64) и `num_warps`/`num_stages` задаются в вызове;
обязательное ограничение `group_size % block_k == 0` гарантирует, что блок
K никогда не пересекает границу группы scale. Допуск сверки с эталоном
`rtol=atol=2e-2` зафиксирован в тестах; фактические ошибки и latency —
`results/gemm/gemm_vs_reference.csv`.

## GEMM benchmark и память (этап 4)

`uv run python scripts/benchmark_int4_gemm.py` (есть `--smoke`) честно
сравнивает BF16 и INT4 на уникальных формах целевых слоёв Llama
(M = 128/512/2048). Перед измерениями для каждой конфигурации подбирается
тайлинг (отдельная фаза, все кандидаты — в `autotune_int4_gemm.csv`),
затем замеряются через CUDA events с прогревом: `gemm_kernel_only`
(BF16 `x@W.T` против INT4 fused), `full_op_bias` (`F.linear` против
INT4 с bias-эпилогом — он добавлен в кернел этапом 4, bias синтетический,
целевые слои Llama без bias), диагностический `reference_path` и
`weight_prep` (квантизация + упаковка, в latency GEMM не входит).
Артефакты: `results/gemm/int4_gemm_bench.csv` (median/mean/std/p95,
TFLOP/s по формуле 2·M·N·K/t, rows/s, speedup, байты весов и коэффициент
сжатия, пики VRAM), `int4_gemm_bench_raw.json` (сырые времена и мета:
commit, версии, clock/power, seed, тайлинг), `latency.png`, `speedup.png`,
снимок clock/power ограничений GPU в
`results/environment/environment_stage4.txt` (значения частот записаны
до начала benchmark; динамика частот во время измерений не
логировалась). Замеры идут на текущем CUDA-устройстве
(`--device cuda:N` переключает его).
Итог: INT4 пока медленнее cuBLAS BF16 на всех конфигурациях
(speedup 0,41–0,82, растёт с M) при экономии памяти весов в 3,88 раза —
анализ в `reports/task_reports/stage_4_report.md`.

## QuantLinear и интеграция с Llama (этап 5)

`int4_llm.layers.quant_linear.QuantLinear` — слой `x @ W^T + b` с весами в
packed INT4 (буфер `packed_weight` int8 `[N, ceil(K/2)]`, scales FP16
`[N, ceil(K/G)]`, исходные размеры и bias как у `nn.Linear`).
`from_linear` на CUDA квантует и упаковывает веса Triton-кернелами (квантизация
побитово идентична reference-формуле); на CPU оба шага идут reference-путём
(layout идентичен); full-precision вес
в объекте не хранится (в debug-режиме — непостоянный buffer
`original_weight_debug`, вне state_dict). Вход любой размерности `[..., K]`:
leading-размеры сворачиваются в M, вызывается GEMM, форма восстанавливается.
На CUDA forward считает Triton-кернел этапа 3/4, на CPU — torch-эталон той же
семантики (путь тестов, не подмена кернела в замерах). Слой inference-only,
backward не реализован.

`int4_llm.model.replace_layers.replace_target_linear_layers` заменяет
целевые Linear (признак `discover_linear_layers`, не имена) и возвращает
`ReplaceStats` с побайтовым учётом; `int4_llm.model.checkpoint` хранит
quantized checkpoint (`format_version` + metadata + config + state_dict) и
загружает его в skeleton-модель из config самого checkpoint — повторной
квантизации исходной модели нет.

`uv run python scripts/quantize_llama.py` (есть `--smoke`) на
`unsloth/Llama-3.2-1B-Instruct`: сверка слоя с reference (max|diff| 0,0039
в допуске 2e-2), forward блока и всей модели без NaN/Inf, замена 112 слоёв
(пропущен `lm_head`), целевые веса 1 946 157 056 → 501 743 616 байт
(×3,879), logits до/после на фиксированных промптах
(`results/quantization/logits_comparison.csv`), послойные ошибки квантизации
весов (`layer_weight_errors.csv`, mean MAE 0,0022), статистика замены
(`replacement_stats.json`), checkpoint и загрузка с `HF_HUB_OFFLINE=1` —
logits загруженной модели побитово совпадают. Сравнение скорости и
perplexity — этап 6 (ниже).


## Perplexity WikiText-2 (этап 6)

Методика — `int4_llm.evaluation.perplexity`: склеенный test-сплит
`Salesforce/wikitext` (config `wikitext-2-raw-v1`, ревизия
`b08601e04326c7…` запинена в конфиге и передаётся в `load_dataset`)
токенизируется модельным токенизатором, обрабатывается окнами длины 1024 со
сдвигом 512 (зафиксировано в `configs/llama_3_2_1b.yaml`); каждый токен,
кроме первого, засчитывается ровно в одном окне с наибольшим контекстом,
NLL накапливается в FP32, `PPL = exp(NLL / засчитанных токенов)`, оценка под
`inference_mode`.

`uv run python scripts/evaluate_ppl.py --model baseline|int4`
(smoke — `--max-batches 2`, CSV не пишет). baseline — BF16-эталон;
int4 — та же модель, все 112 Linear decoder-блоков заменены на QuantLinear
(`lm_head`, эмбеддинги и нормы остались в BF16), активации BF16. Квантизация
и упаковка при сборке — reference-путём на CPU (layout побитово совпадает с
Triton-упаковкой, этап 2), GEMM на GPU считается Triton-кернелом. Оба прогона идут через один код (`compute_perplexity_sliding`,
`build_ppl_row`) и отличаются только метаданными строки CSV
(`results/perplexity/baseline_ppl.csv`, `int4_ppl.csv`).

Итог (289 075 засчитанных токенов): baseline PPL 12,517427 — побитово
совпал с этапом 0 (методика детерминирована); INT4 PPL 16,248415,
Δ +3,730988 (+29,8%), NLL +10,3%; пик памяти GPU 3,79 → 2,34 ГБ (−38,1%).

## Известные проблемы

- Triton INT4 GEMM медленнее cuBLAS BF16 на всех замеренных формах
  (speedup 0,41-0,82): выгода INT4 в этом design point — память, а не
  скорость; ускорение требует native INT4/иных приёмов за рамками ТЗ.
- Рост PPL +29,8% — следствие RTN-квантизации без коррекции ошибок
  (AWQ/GPTQ-класс подходов вне объёма ТЗ).
- `QuantLinear` inference-only: backward не реализован, обучение с
  квантизованными весами не поддерживается.
- `mypy` в проект не настроен (отчёты этапов помечают проверку BLOCKED);
  `ruff format --check` не является гейтом — drifted-форматирование
  предсуществует и в HEAD.
- Динамика частот/питания GPU во время бенчмарка не логировалась;
  зафиксированы только значения до начала замеров
  (`results/environment/environment_stage4.txt`).
