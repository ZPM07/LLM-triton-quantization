# LLM-triton-quantization (int4-llm)

Собственная квантизация весов LLM в signed INT4 (симметричная per-group,
group size 128 вдоль K), упаковка двух INT4 в INT8-байт и восьми INT4 в
INT32-слово, и Triton GEMM `Y = X @ Ŵᵀ` для BF16-активаций: кернел загружает
packed INT4, извлекает nibble со sign extension, применяет групповые scales,
восстанавливает BF16 и считает `tl.dot` — без полного распакованного тензора
весов в глобальной памяти. Квантизованные слои интегрируются в
`unsloth/Llama-3.2-1B-Instruct`; сравниваются latency, память и perplexity
на WikiText-2 с BF16 baseline.

## Установка

```bash
uv sync
```

Python 3.12, менеджер — uv. Требуется NVIDIA GPU (CUDA) для кернелов,
интеграции и бенчмарков; reference-квантизация и packing работают на CPU.

## Тесты

```bash
uv run pytest tests -m "not gpu"   # CPU-тесты
uv run pytest tests                # полные тесты (нужна свободная GPU)
```

## Квантизуемые слои

Все `nn.Linear` внутри трансформер-блоков (attention и MLP проекции).
Область определяется программно: целевой слой — `nn.Linear`, вложенный в
`nn.ModuleList` стека декодер-блоков. `embed_tokens` и `lm_head` не
квантизуются.

## Состояние

Каркас репозитория развёрнут по техническому заданию. Этап 0 (проверка
окружения, инспекция модели, BF16 baseline), этап 1 (PyTorch reference
квантизации) и этап 2 (packing/unpacking reference и Triton-кернелы)
выполнены, артефакты в `results/`. Порядок работ, формат данных, отчётов и
критерии приёмки определяет технический контракт проекта.

## Reference-квантизация (этап 1)

Симметричная per-group: `amax` и `scale` считаются в FP32, `scale`
хранится в FP16, группа — 128 элементов вдоль K. `Q = clip(round(W/s),
-8, 7)` c округлением `torch.round` (round-half-to-even), `Q` в `int8`.
При `amax = 0` scale равен 1 и все `Q = 0`. Из-за деления amax на 7
формула не порождает значение `-8`, хотя формат хранения signed INT4
его допускает.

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
