# Отчёт по этапу 0: проверка окружения, модели и baseline

## 1. Статус
- DONE
- Дата: 2026-11-07
- Commit: `a391d74-dirty` — файлы этапа ещё не закоммичены (коммит по решению пользователя); все артефакты `results/` сняты на этом дереве
- GPU/окружение: 2× NVIDIA RTX 4090 24 ГБ (использовался cuda:0, обе свободны на момент прогонов), драйвер 580.105.08, CUDA runtime 13.2, torch 2.15.0+cu132, triton 3.9.0, transformers 4.57.6, datasets 5.0.1, Python 3.12.3

## 2. Что реализовано
- `src/int4_llm/evaluation/environment.py` — снимок окружения (версии, GPU, git commit, Triton smoke), `results/environment/environment.txt`.
- `src/int4_llm/model/inspect.py` + `scripts/inspect_model.py` — программное обнаружение всех `nn.Linear`, признак целевого слоя, smoke forward pass, `results/model_layers.csv`.
- `src/int4_llm/evaluation/benchmark.py` + `scripts/benchmark_gemm.py` — замер latency BF16 GEMM на CUDA events для M=128/512/2048 на всех уникальных формах целевых слоёв; `results/benchmarks/baseline_gemm.csv` (агрегаты) и `baseline_gemm_raw.json` (сырые времена всех итераций).
- `src/int4_llm/evaluation/perplexity.py` + `scripts/evaluate_ppl.py` — baseline perplexity BF16 на WikiText-2 (test) методом скользящих окон; `results/perplexity/baseline_ppl.csv`.
- `tests/test_stage0_baseline.py` — 14 CPU-тестов + 1 GPU-тест (маркер `gpu`).
- README: зафиксировано правило выбора квантизуемых слоёв (требование контракта).

## 3. Изменённые файлы
Новые: `src/int4_llm/evaluation/environment.py`, `src/int4_llm/evaluation/benchmark.py`, `src/int4_llm/evaluation/perplexity.py`, `src/int4_llm/model/inspect.py`, `scripts/inspect_model.py`, `scripts/benchmark_gemm.py`, `scripts/evaluate_ppl.py`, `tests/test_stage0_baseline.py`, артефакты `results/model_layers.csv`, `results/environment/environment.txt`, `results/benchmarks/baseline_gemm.csv`, `results/benchmarks/baseline_gemm_raw.json`, `results/perplexity/baseline_ppl.csv`.
Изменённые: `README.md` (секции «Квантизуемые слои» и «Состояние»).

## 4. Технические решения
- Форматы тензоров: `W [N,K]` (`out_features=N`, `in_features=K`), GEMM baseline — `Y = X @ W.T`, `X [M,K]`, BF16.
- Shapes/strides: исходный dtype чекпоинта — `torch.bfloat16` (зафиксирован из config чекпоинта); bias во всех 113 Linear отсутствует; 112 целевых слоёв, 4 уникальные формы: q/o_proj (2048×2048)×32, k/v_proj (512×2048)×32, gate/up_proj (8192×2048)×32, down_proj (2048×8192)×16.
- Область квантизации (программный критерий, не по именам): `nn.Linear`, вложенный в `nn.ModuleList` (стек декодер-блоков). `lm_head` — вне ModuleList, не целевой; `embed_tokens` — не Linear. Итог: 112 целевых слоёв, 1.812 GiB весов BF16; `lm_head` (0.49 GiB) вне области.
- Методика latency: прогрев 25 итераций, 100 измерительных, по одной операции `x @ w.t()` на замер, тайминг `torch.cuda.Event(enable_timing=True)` на итерацию, статистики median/mean/std/p95 по 100 замерам; сырые времена — в JSON.
- Методика perplexity (предложение для фиксации на этапе 6): все тексты test-сплита склеиваются `"\n\n"`, токенизация без спецтокенов (289076 токенов); скользящие окна `seq_len=1024`, `stride=512`; каждый токен (кроме первого) засчитывается ровно в одном окне с наибольшим контекстом (перекрытие маскируется); NLL в FP32, `PPL = exp(NLL/токенов)`; засчитано 289075 токенов = n−1, покрытие полное.
- Допущения: `HF_HOME` указывает в `models/hf` (устанавливается в скриптах до импорта transformers); CSV-артефакты пишутся в подкаталоги `results/`, заданные в `int4_llm.paths` (`benchmarks/`, `perplexity/`, `environment/`), `model_layers.csv` — в корень `results/`; имена соответствуют артефактам контракта (`baseline_gemm.csv`, `environment.txt`, `model_layers.csv`); кодирование CSV — LF.

## 5. Проверки
| Проверка | Команда | Результат |
|---|---|---|
| CPU-тесты | `uv run pytest tests -m "not gpu"` | PASS (14 passed) |
| Полные тесты (GPU) | `uv run pytest tests` | PASS (15 passed) |
| Снимок окружения + Triton smoke | `uv run python -c "...save_environment_snapshot..."` (см. §9) | PASS (`triton_smoke: PASS`) |
| Загрузка модели и tokenizer, forward | `uv run python scripts/inspect_model.py` | PASS (logits (1,5,128256), конечные) |
| Инспекция слоёв | та же команда | PASS (113 Linear, 112 целевых, CSV записан) |
| Бенчмарк smoke | `uv run python scripts/benchmark_gemm.py --smoke` | PASS |
| Бенчмарк полный | `uv run python scripts/benchmark_gemm.py` | PASS (12 строк) |
| PPL smoke | `uv run python scripts/evaluate_ppl.py --max-batches 2` | PASS (2 окна, CSV не записан) |
| PPL полный | `uv run python scripts/evaluate_ppl.py` | PASS (564/564 окон) |

## 6. Численные результаты
- Ошибки/метрики: сравнение с reference на этом этапе не применимо (reference квантизации — этап 1).
- Время, BF16 GEMM latency (медиана, мс; M=128/512/2048):
  - q_proj/o_proj (N=2048,K=2048): 0.0164 / 0.0317 / 0.1116
  - k_proj/v_proj (N=512,K=2048): 0.0130 / 0.0155 / 0.0317
  - gate_proj/up_proj (N=8192,K=2048): 0.0317 / 0.1116 / 0.4426
  - down_proj (N=2048,K=8192): 0.0351 / 0.1188 / 0.4362
- Память: целевые веса BF16 — 1 946 157 056 байт (1.812 GiB); пик аллокаций torch при оценке PPL — 3.79 ГБ.
- Baseline perplexity: 12.5174 (289075 токенов, 12.7 с, методика §4).
- Сравнение с reference: не применимо на этапе 0.

## 7. Непроверенные части и ограничения
- Методика PPL (окна 1024/512, склейка `"\n\n"`) — предложение; на этапе 6 её нужно зафиксировать как единственную для baseline и quantized замеров. Числовой результат PPL корректно сравнивать только с замерами на идентичной методике.
- `scripts/run_experiments.py` из структуры контракта не создан: это обёртка прогонов экспериментов, она относится к этапам 4–7; на этапе 0 каждый запускаемый скрипт самодостаточен.
- Скорость скачивания с HuggingFace на машине ~4 МБ/с; веса (~2.4 ГБ) закэшированы в `models/hf`, повторные запуски без сети.
- В CSV `git_commit = a391d74-dirty`, так как код этапа на момент замеров не был закоммичен.

## 8. Проблемы и отклонения от ТЗ
- В `evaluation/` добавлен модуль `environment.py`, отсутствующий в рекомендуемой структуре (контракт допускает небольшие изменения с объяснением): сбор снимка окружения нужен и скриптам, и тестам, а дублировать его в трёх скриптах хуже.
- transformers 4.57 печатает предупреждение о переименовании `torch_dtype` → `dtype`; загрузка использует старый аргумент, работающий и в pinned версии (4.51–4.57); предупреждение не влияет на результаты.
- Иных отклонений нет; Triton на этом этапе не использовался, кроме smoke-проверки компиляции.

## 9. Как воспроизвести
```bash
uv sync
# обе GPU должны быть свободны:
nvidia-smi
# 1) снимок окружения:
uv run python -c "from int4_llm.evaluation.environment import save_environment_snapshot; from int4_llm.paths import ENVIRONMENT_RESULTS_DIR; save_environment_snapshot(ENVIRONMENT_RESULTS_DIR / 'environment.txt')"
# 2) модель, инспекция слоёв, smoke forward (первый запуск скачивает ~2.4 ГБ в models/hf):
uv run python scripts/inspect_model.py
# 3) BF16 baseline GEMM (smoke, затем полный):
uv run python scripts/benchmark_gemm.py --smoke
uv run python scripts/benchmark_gemm.py
# 4) baseline perplexity (smoke, затем полный):
uv run python scripts/evaluate_ppl.py --max-batches 2
uv run python scripts/evaluate_ppl.py
# тесты:
uv run pytest tests -m "not gpu"   # CPU
uv run pytest tests                # с GPU-тестом
```

## 10. Критерии приёмки
| Критерий | Статус | Доказательство |
|---|---|---|
| Модель и tokenizer загружаются | PASS | вывод `inspect_model.py`, smoke forward OK |
| Forward pass на коротком входе успешен | PASS | logits (1,5,128256), все конечные |
| Список всех линейных слоёв и размеров | PASS | `results/model_layers.csv` (113 строк) |
| Целевые слои определены и зафиксированы | PASS | 112 целевых (критерий §4), README + CSV `is_target_quantize` |
| BF16 baseline benchmark воспроизводится | PASS | `baseline_gemm.csv` (12 строк), повторный прогон сошлся |
| Baseline PPL измерен | PASS | `baseline_ppl.csv`: 12.5174 |
| Результаты и версии библиотек сохранены | PASS | `results/environment/environment.txt`, CSV с версиями |

## 11. Следующий этап
- Что готово к передаче: зафиксированные формы/dtype слоёв, методика latency, работающий baseline PPL, инфраструктура снимка окружения и CSV-схем.
- Что блокирует продолжение: ничего; требуется подтверждение пользователя по этому отчёту.
- Требуется ли решение пользователя: (1) закоммитить ли файлы этапа текущим составом; (2) подтвердить методику PPL 1024/512 как базовую для этапа 6; (3) на этапе 1 выбрать формат хранения scales (fp16 или bf16) — потребует решения на старте этапа 1.

Этап 1 не начат.
