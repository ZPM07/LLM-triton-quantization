# Отчёт по этапу 1: PyTorch reference quantization

## 1. Статус
- DONE
- Дата: 2026-11-07
- Commit: этап 0 закоммичен (`56f7064`); файлы этапа 1 — в рабочем дереве до подтверждения отчёта
- GPU/окружение: тот же, что в отчёте этапа 0 (`results/environment/environment.txt`); все проверки этапа — CPU

## 2. Что реализовано
- `src/int4_llm/quantization/reference.py` — эталонная квантизация:
  `quantize_weight_reference`, `dequantize_weight_reference`,
  `compute_quantization_error`, структуры `QuantizedWeightReference` и
  `QuantizationErrorMetrics`; экспорт через `int4_llm.quantization`.
- `tests/test_quantization.py` — 58 CPU-тестов (TDD: сначала RED на ImportError, затем GREEN).
- `configs/llama_3_2_1b.yaml` — `scale_store_dtype: float16` зафиксирован (решение пользователя).
- Проверка новых полей конфига добавлена в `tests/test_stage0_baseline.py`.
- README: описание reference-квантизации и округления.

## 3. Изменённые файлы
Новые: `src/int4_llm/quantization/reference.py`, `tests/test_quantization.py`.
Изменённые: `src/int4_llm/quantization/__init__.py` (экспорт),
`configs/llama_3_2_1b.yaml` (`scale_store_dtype`), `tests/test_stage0_baseline.py`
(проверка конфига), `README.md`, `scripts/{inspect_model,benchmark_gemm,evaluate_ppl}.py`
(убрана аннотация `-> None` у `def main()` по конвенции стиля).

## 4. Технические решения
- Формула (зафиксирована контрактом, не менялась): для группы g строки n
  `a = max |W[n,k]|` (FP32); `s = a/7` при `a > 0`, иначе `s = 1`;
  `Q = clip(round(W/s), -8, 7)`; `W_hat = Q * s`.
- Округление: `torch.round` — round-half-to-even (банковское); поведение
  зафиксировано точным тестом: при `s = 1.0` значения
  `[0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 7.0]` дают
  `Q = [0, 2, 2, 4, 0, -2, -2, 7]`.
- Значение `-8` формулой не порождается (деление amax на 7 даёт |Q| ≤ 7),
  но формат signed INT4 его допускает; деквантизация обрабатывает `Q = -8`
  корректно (тест с `s = 2.0` даёт `-16.0`).
- Порядок dtype: арифметика квантизации — FP32; scales сохраняются в FP16
  (выбран и зафиксирован fp16); деление при квантизации идёт по FP32-scale
  (по формуле), а восстановление — по сохранённому FP16-scale: W_hat
  воспроизводит то, что реально доступно потребителям (будущим кернелам).
  Для amax, точно представимых в FP16, потеря равна нулю (покрыто точными
  тестами).
- `K`, не кратный 128: FP32-копия дополняется нулями справа до `padded_k`;
  ноль не влияет на `max |w|` группы (`|0| = 0 ≤ amax`), scale последней
  группы считается по реальным элементам; `Q` обрезается до истинной K.
  Точка проверки: `K = 129`, хвостовой элемент `-7.0` → `scale[1] = 1.0`,
  `Q[128] = -7`.
- Нулевые группы: `s = 1`, `Q = 0`, `W_hat = 0` без NaN/Inf (тесты на
  нулевой матрице и нулевой строке внутри ненулевой).
- Возвращаемая структура: `QuantizedWeightReference(q: int8 [N,K],
  scales: fp16 [N, ceil(K/128)], original_shape, original_dtype,
  group_size, metadata)`, metadata: method, qmin/qmax,
  rounding=round_half_to_even, scale_compute_dtype, scale_store_dtype,
  num_groups, padded_k.
- `dequantize_weight_reference` принимает и `QuantizedWeightReference`, и
  контрактную форму `(Q, scales, original_shape)`; dtype выхода —
  исходный dtype (для reference) или явный `output_dtype`.
- Входная валидация: не-2D, не-float и `group_size <= 0` → ValueError с
  русским сообщением и error-логом; `assert` в продакшен-коде нет.

## 5. Проверки
| Проверка | Команда | Результат |
|---|---|---|
| RED-фаза TDD (тесты до реализации) | `uv run pytest tests/test_quantization.py -q` | PASS (ImportError — ожидаемая причина) |
| CPU-тесты | `uv run pytest tests -m "not gpu"` | PASS (72 passed) |
| Полные тесты | `uv run pytest tests` | PASS (73 passed) |
| Метрики на синтетике и реальных весах | команда из раздела 9 | PASS (без NaN/Inf) |

## 6. Численные результаты
Синтетика (seed 42, group_size 128, scales fp16; MAE / RMSE / max_abs):

| Матрица | dtype | MAE | RMSE | max_abs |
|---|---|---|---|---|
| randn (8,128) | fp32 | 9.482e-02 | 1.108e-01 | 2.206e-01 |
| randn (17,129) | fp32 | 1.048e-01 | 1.219e-01 | 2.693e-01 |
| randn (2048,2048) | fp32 | 1.001e-01 | 1.172e-01 | 3.604e-01 |
| randn (2048,2048) | fp16 | 1.002e-01 | 1.173e-01 | 3.936e-01 |
| randn (2048,2048) | bf16 | 1.001e-01 | 1.172e-01 | 3.750e-01 |
| uniform (8,128) | fp32 | 3.476e-02 | 4.057e-02 | 7.086e-02 |
| с выбросом 1e3 (17,129) | fp32 | 6.969e-04 | 3.068e-03 | 1.250e-01 |
| нулевая (8,128) | fp32 | 0 | 0 | 0 |

Порядок MAE ≈ 0.1 для N(0,1) согласуется с теорией: шаг квантования
`2*amax/(2*7)` при amax≈3.5 составляет ≈0.5, средняя ошибка — ≈шаг/4.

Реальные веса `unsloth/Llama-3.2-1B-Instruct` (блок 0, BF16, CPU):

| Слой | Форма | MAE | RMSE | max_abs |
|---|---|---|---|---|
| q_proj | 2048×2048 | 3.563e-03 | 4.610e-03 | 4.810e-02 |
| k_proj | 512×2048 | 4.835e-03 | 6.271e-03 | 4.614e-02 |
| v_proj | 512×2048 | 9.481e-04 | 1.153e-03 | 4.639e-03 |
| o_proj | 2048×2048 | 1.213e-03 | 1.495e-03 | 2.234e-02 |
| gate_proj | 8192×2048 | 1.961e-03 | 2.332e-03 | 4.199e-02 |
| up_proj | 8192×2048 | 1.753e-03 | 2.060e-03 | 2.039e-02 |
| down_proj | 2048×8192 | 1.780e-03 | 2.118e-03 | 3.955e-02 |

Агрегат по всем 112 целевым слоям (5.0 с на CPU): MAE mean 2.162e-03
(max 4.835e-03), RMSE mean 2.653e-03 (max 6.271e-03), max_abs max
8.496e-02. Это погрешность самих весов; влияние на perplexity
измеряется на этапе 6.

## 7. Непроверенные части и ограничения
- Экспериментального влияния квантизации на качество модели не меряли —
  это этап 6; здесь только погрешность восстановления весов.
- Производительность reference-реализации не оптимизирована (CPU, одна
  батчинг-операция на матрицу); скорость — предмет Triton-кернелов.
- FP16-scales ограничивают amax сверху ~65504 (для весов Llama с
  запасом: максимальный observed amax много меньше); для произвольных
  входных матриц с экстремально большими весами это ограничение нужно
  помнить.

## 8. Проблемы и отклонения от ТЗ
- Отклонений нет. `dequantize_weight_reference` расширяет контрактную
  сигнатуру `(Q, scales, original_shape)` поддержанием объекта reference —
  обратная совместимость сохранена, обе формы покрыты тестами.
- Тестовое ожидание в ручном расчёте метрик было ошибочным на первых
  порах (MAE/ RMSE перепутаны местами); реализация верна, ошибка
  исправлена в тесте, арифметика перепроверена вручную:
  diffs `[0.5, 0, 1, 1]` → MAE 0.625, RMSE 0.75.

## 9. Как воспроизвести
```bash
uv run pytest tests -m "not gpu"   # 72 passed
uv run pytest tests                # 73 passed (включая GPU-тест этапа 0)
# метрики для раздела 6 (CPU, локальный кэш моделей):
uv run python - <<'EOF'
import os, torch
from int4_llm.paths import HF_HOME_DIR
os.environ["HF_HOME"] = str(HF_HOME_DIR)
from int4_llm.quantization.reference import (compute_quantization_error,
                                             dequantize_weight_reference,
                                             quantize_weight_reference)
torch.manual_seed(42)
w = torch.randn(2048, 2048, dtype=torch.bfloat16)
ref = quantize_weight_reference(w)
print(compute_quantization_error(w, dequantize_weight_reference(ref)))
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    "unsloth/Llama-3.2-1B-Instruct", dtype=torch.bfloat16, local_files_only=True)
w = model.model.layers[0].self_attn.q_proj.weight
ref = quantize_weight_reference(w)
print(compute_quantization_error(w, dequantize_weight_reference(ref)))
EOF
```

## 10. Критерии приёмки
| Критерий | Статус | Доказательство |
|---|---|---|
| Все Q в [-8, 7] | PASS | тест форм/diапазона на всех формах и dtype |
| Нулевые группы без NaN/Inf | PASS | тесты нулевой матрицы и нулевой строки |
| Восстановленная матрица: исходная форма и dtype | PASS | параметризованный тест 7 форм × 3 dtype |
| Тесты: случайные, нули, константы, отрицательные, выбросы, K<128, K не кратно 128 | PASS | `tests/test_quantization.py` (58 тестов) |
| Формула и rounding задокументированы | PASS | docstring модуля, README, раздел 4 |
| Все CPU-тесты проходят | PASS | `72 passed, 1 deselected` |

## 11. Следующий этап
- Что готово к передаче: эталонная квантизация с фиксированными формулой,
  округлением и форматами; метрики погрешности на реальных весах как
  базовая линия для проверки Triton-кернелов (этап 1 → 2: тривиальный
  pack/unpack должен сохранять значения Q без изменений).
- Что блокирует продолжение: ничего; нужно подтверждение пользователя.
- Требуется ли решение пользователя: подтверждение отчёта.

Этап 2 не начат.
