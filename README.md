# INT4-квантизация весов LLM на Triton

Учебный проект: собственные GPU-кернели квантизации FP16-весов и инференса с INT4-весами для `unsloth/Llama-3.2-1B-Instruct`.

## Задание и статус

| Этап | Что требуется | Статус |
|---|---|---|
| 1 | FP16 → INT4, упаковка в INT8/INT32 | Готово: Kaggle T4, 37 тестов и 23 проверочные матрицы прошли |
| 2 | Умножение BF16-активаций на INT4-веса | Готово: Kaggle L4, 57 тестов и 30 умножений прошли |
| 3 | Сравнение с BF16 matmul, 128/512/2048 токенов | Не реализовано |
| 4 | `QuantLinear` и замена всех Linear в Llama | Не реализовано |
| 5 | Скорость модели и perplexity на WikiText-2 | Не реализовано |

Общий согласованный план: [LLM_INT4_PROJECT_PLAN.md](LLM_INT4_PROJECT_PLAN.md).
Алгоритм, фактические проверки и ограничения первого этапа: [reports/TASK1_REPORT.md](reports/TASK1_REPORT.md).

Первый этап проверен на Kaggle Tesla T4: PyTorch `2.5.1+cu124`, Triton `3.1.0`, Python `3.12.3`. На всех 23 матрицах байты INT4 и FP16-масштабы точно совпали с PyTorch-эталоном. Проверены все пять уникальных размеров Linear Llama, включая `lm_head`. [GPU-результаты](results/kaggle/task1_gpu_validation.json), [JUnit](results/kaggle/task1_pytest.xml) и [лог запуска](results/kaggle/llm-int4-project-task1-validation.log) сохранены в репозитории.

## Реализация первого этапа

- Собственный Triton-кернель выполняет вычисление масштабов, квантизацию и упаковку за один запуск. Одна Triton-программа обрабатывает до восьми групп одной строки.
- Группа: 128 последовательных весов строки. Значения INT4: `[-7, 7]`, код `-8` не используется.
- Один масштаб FP16 на группу, редукция и деление в FP32. Квантизация использует именно округлённый сохраняемый масштаб.
- Округление: к ближайшему целому, при равенстве — к чётному.
- Два INT4-веса в одном **знаковом INT8**: чётный столбец в младших четырёх битах, нечётный — в старших.
- Поддерживаются нечётная ширина, неполная последняя группа и неконтинуальные входы с положительными strides. Отсутствующий последний вес кодируется нулём.
- Вход: конечные FP16-значения, непустая 2D-матрица. Обучение и обработка NaN/Inf вне контракта.

```python
import torch
from llm_int4 import quantize, dequantize_reference

W = torch.randn((512, 2048), dtype=torch.float16, device="cuda")
Q = quantize(W)
print(Q.packed.shape, Q.scales.shape)  # [512, 1024], [512, 16]
print(Q.storage_bytes())

# Только для проверки; matmul восстанавливает блоки внутри кернеля.
W_restored = dequantize_reference(Q, dtype=torch.bfloat16)
```

`PackedInt4` не сохраняет исходную FP16-матрицу. Поля `shape`, `group_size`, `packed` и `scales` образуют интерфейс для matmul.

## Память: что именно уменьшается в 4 раза

Для 128 весов: FP16 — 256 байт; упакованный INT4 — 64 байта; масштаб FP16 — ещё 2 байта.

- **Сами упакованные веса: ровно 4×.**
- **Веса вместе с масштабами: 256 / 66 ≈ 3,8788×.**
- Для нечётной ширины и неполных групп есть дополнительное выравнивание.

Это размер сохраняемых тензоров, а не обещание четырёхкратного уменьшения всей VRAM: вход W, временные данные, Python-метаданные и CUDA allocator считаются отдельно. Для пяти размеров весов Llama ширина кратна 128.

## Второй этап: BF16 × INT4

```python
from llm_int4 import matmul

X = torch.randn((128, 2048), dtype=torch.bfloat16, device="cuda")
Y = matmul(X, Q)  # [128, 512], BF16
```

Кернель восстанавливает блоки INT4-весов внутри вычисления, округляет их в BF16, накапливает произведение в FP32 и возвращает BF16. Отдельная полная матрица восстановленных весов не выделяется. Поддерживаются M=1, произвольные хвосты M/N/K, размеры групп формата первого этапа и неконтинуальные X.

Кернель требует GPU sm80+ с нативными BF16 Tensor Cores, например L4. На T4 он выдаёт ошибку о неподдерживаемом GPU. Формат BF16 сохраняется согласно заданию.

```bash
python -m pytest -q
python scripts/run_task2.py --device cpu --output results/task2_cpu_validation.json
python scripts/run_task2.py --device cuda --large --output results/task2_gpu_validation.json
python scripts/build_kaggle_task2.py
kaggle kernels push -p kaggle/task2
kaggle kernels output makskhan/llm-int4-project-task2-validation -p results/kaggle_task2
python scripts/write_task2_report.py
```

`--large` проверяет все пять размеров W при M=1/128/512/2048. Ошибка кернеля относительно деквантизованных весов и ошибка квантизации относительно исходных весов учитываются отдельно.

Второй этап проверен на настоящей NVIDIA L4 (sm89): 57 тестов без пропусков и 30 случаев умножения, включая все пять форм W при M=1/128/512/2048. Окружение: PyTorch 2.10.0+cu128, Triton 3.6.0, Python 3.12.13. [GPU-результаты](results/kaggle_task2/task2_gpu_validation.json) и [JUnit](results/kaggle_task2/task2_pytest.xml).

Доступ к L4×4 получен через notebook, привязанный к `gemma-4-developer-agent`, с выключенным интернетом и образом прежних Gemma-экспериментов. Модель Gemma не загружается, используется одна карта cuda:0. Тестовый инструмент pytest уже есть в образе; установки через интернет не требуются. Такая L4-сессия расходует бесплатную GPU-квоту со ставкой 2×. Ранние standalone-проверки не давали доступа к L4; их результаты сохранены как история.

Мини-отчёт второго этапа: [reports/TASK2_REPORT.md](reports/TASK2_REPORT.md). Сравнение скорости с BF16 matmul относится к этапу 3.

## Локальная проверка на CPU

Python 3.10+, PyTorch 2.5+:

```bash
python -m pip install -e '.[test]'
python -m pytest tests/test_reference.py tests/test_gpu.py -q
python scripts/run_task1.py --device cpu --output results/task1_cpu_validation.json
```

CPU-эталон работает без установки Triton. GPU-тесты на CPU явно пропускаются; CPU-результаты не являются проверкой Triton-кернеля.

## Проверка на NVIDIA GPU

Для L4 и более новых поддерживаемых GPU устанавливается совместимая с окружением пара PyTorch/Triton:

```bash
python -m pip install -e '.[gpu,test]'
python -m pytest tests/test_reference.py tests/test_gpu.py -q
python scripts/run_task1.py --device cuda --large --output results/task1_gpu_validation.json
```

`--device cuda` запрещает тихий переход на CPU. `--large` добавляет все пять уникальных форм весов Llama, включая `[128256, 2048]`. Сами веса модели не загружаются: для этапа 1 используются воспроизводимые синтетические FP16-матрицы.

### Kaggle

Для первого этапа подготовлен **отдельный приватный T4-ноутбук без привязки к соревнованиям**. BF16-умножение здесь ещё не требуется. На T4 запускающий скрипт устанавливает `torch==2.5.1` и `triton==3.1.0` и выполняет проверки в новых Python-процессах. Если системный Python новее 3.12, скрипт через `uv` создаёт отдельное окружение Python 3.12. Требуется интернет для установки Python и зависимостей.

Текущий Triton официально поддерживает NVIDIA CC 8.0+, тогда как Triton 3.1 заявляет CC 7.0+. Основная цель последующих BF16-этапов остаётся L4; проверка этапа 1 на T4 не означает выполнения этапов 2–5 на T4.

```bash
python scripts/build_kaggle.py
kaggle kernels push -p kaggle/task1
kaggle kernels status makskhan/llm-int4-project-task1-validation
kaggle kernels output makskhan/llm-int4-project-task1-validation -p results/kaggle
python scripts/write_task1_report.py
```

Команда `kernels push` создаёт версию и запускает выполнение, расходуя GPU-квоту. Четыре GPU не требуются; код использует устройство `cuda:0`.

В GPU-прогоне сохраняются JUnit XML, JSON с результатами, версии окружения и SHA256 исходников. Публикация notebook и отправка в соревнование не требуются.

## Файлы

| Путь | Назначение |
|---|---|
| `src/llm_int4/format.py` | Общий контракт упакованной матрицы |
| `src/llm_int4/reference.py` | Независимые от Triton операции PyTorch |
| `src/llm_int4/kernels.py` | Собственный Triton-кернель |
| `src/llm_int4/quantize.py` | CUDA API и проверка аргументов |
| `src/llm_int4/matmul.py` | BF16 × INT4 API и эталон |
| `src/llm_int4/matmul_kernel.py` | Распаковка и матричное умножение внутри тайлов |
| `tests/` | Известные байты, округление, края, память, GPU-сравнение |
| `scripts/run_task1.py` | Проверки первого этапа, JSON-артефакт |
| `scripts/run_task2.py` | Проверки второго этапа, JSON-артефакт |
| `scripts/build_kaggle.py` | Воспроизводимая упаковка исходников для Kaggle |
| `scripts/write_task1_report.py` | Мини-отчёт из фактических результатов |
| `kaggle/task1/` | Подготовленный standalone запуск и метаданные |
| `results/` | Фактические результаты запусков |

## Источники

- [Triton precise division](https://triton-lang.org/main/python-api/generated/triton.language.div_rn.html).
- [Triton libdevice](https://triton-lang.org/main/getting-started/tutorials/07-extern-functions.html).
- [PyTorch round: ties-to-even](https://docs.pytorch.org/docs/stable/generated/torch.round.html).
- [Совместимость Triton](https://github.com/triton-lang/triton#compatibility), [Triton 3.1](https://github.com/triton-lang/triton/blob/v3.1.0/README.md#compatibility).
- [Конфигурация Llama](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/blob/main/config.json).
