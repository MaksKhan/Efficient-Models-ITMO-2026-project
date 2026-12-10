# Задание 2. BF16 × INT4

## Реализация

`Y = matmul(X_bf16, Q)` принимает `[M,K]` и `PackedInt4` с исходной формой `[N,K]`; возвращает BF16 `[M,N]`. Формат первого этапа сохранён: два знаковых INT4 в INT8, FP16 scale на группу из 128 весов строки.

Одна Triton-программа вычисляет тайл выхода: загружает блок X, извлекает нужные тетрады W, расширяет знак, умножает на FP16 scales в FP32 и округляет веса в BF16. Кернель накапливает результат в FP32 и сохраняет его в BF16. Маски обрабатывают края M/N/K, strides X передаются явно. Полной восстановленной матрицы и отдельного буфера деквантизации в рабочем кернеле нет.

Для NVIDIA sm80+ реализован `tl.dot` с BF16 operands и Tensor Cores: BM=16 для M≤16, иначе 32; BN=64, BK=64, 4 warps, 2 stages. Автотюнинг и сравнение скорости относятся к следующему этапу.

Рабочий кернель требует sm80+ с нативным BF16. На T4 он выдаёт ошибку о неподдерживаемом GPU. BF16 не заменяется на FP16 или программную эмуляцию.

## Метод проверки

Эталон: `BF16(X.float() @ BF16(dequantize(Q)).float().T)`, TF32 отключён. Допуск сравнения кернеля с эталоном: atol=0.002, rtol=0.01. Это численная ошибка вычисления. Отдельно считается относительная ошибка Фробениуса между эталоном на Q и результатом на исходных BF16-весах. Эта разница характеризует ошибку квантизации.

Подготовлены pytest-тесты на аналитически известный результат, M=1, нечётные размеры и хвосты, group_size=2/128/256/1024, входы со strides, нулевые веса и BF16-активации вне диапазона FP16. Проверяются Q от PyTorch и от Triton-квантизатора.

После прогрева сравнивается дополнительная requested-память при вызове с размером выхода (допуск 4096 байт). Allocated-память сохраняется отдельно: caching allocator может выдать блок крупнее запрошенного тензора. Это проверка рабочего кернеля; эталон восстанавливает полные веса и измеряется отдельно.

## Локальная проверка

CPU: 33 passed, 24 skipped, 0 failures, 0 errors. Эталон проверен на 10 малых матрицах; Triton на CPU не выполнялся.

## Фактическая GPU-проверка

**PASS**: 30 случаев; pytest: 57 passed, 0 skipped, 0 failures, 0 errors.

GPU: `NVIDIA L4`, CC `[8, 9]`. Python `3.12.13 (main, Mar  4 2026, 09:23:07) [GCC 11.4.0]`, PyTorch `2.10.0+cu128`, Triton `3.6.0`, CUDA `12.8`.

Backend фактического запуска: **tensorcore**. Выполнение нативного BF16 Tensor Core пути: **True**. Дата UTC: `2026-11-21T20:08:07.905063+00:00`.

[Kaggle notebook](https://www.kaggle.com/code/makskhan/llm-int4-project-task2-validation), версия 8; [JSON](../results/kaggle_task2/task2_gpu_validation.json), [JUnit](../results/kaggle_task2/task2_pytest.xml), [лог](../results/kaggle_task2/llm-int4-project-task2-validation.log), [receipt](../results/kaggle_task2/download_receipt.json).

SHA256 исходников: `abd780e05a1ad28eb5d5caad5d45353345cc4ee055a0775609cb6bd59525a8e3`.

| Форма W | Проверенные M | Max abs ошибка кернеля | Max относительная ошибка кернеля | Ошибка квантизации, диапазон |
|---|---|---:|---:|---:|
| [2048, 2048] | 1, 128, 512, 2048 | 0.015625 | 8.38797e-05 | 0.11269-0.11729 |
| [512, 2048] | 1, 128, 512, 2048 | 0.015625 | 8.660146e-05 | 0.11104-0.11751 |
| [8192, 2048] | 1, 128, 512, 2048 | 0.015625 | 8.879191e-05 | 0.11717-0.11769 |
| [2048, 8192] | 1, 128, 512, 2048 | 0.03125 | 0.0002171242 | 0.11582-0.11730 |
| [128256, 2048] | 1, 128, 512, 2048 | 0.03125 | 8.792947e-05 | 0.11719-0.11730 |

Максимальный requested-расход сверх размера выхода: 0 байт (порог 4096). Максимальная разница allocated/requested: 1048576 байт. Ранее проверка по allocated-байтам ошибочно считала округление блока аллокатора отдельным рабочим буфером; исправлена методика проверки, сам matmul-кернель не менялся.

## Ресурсы и ограничения

Ранние standalone-запросы Kaggle `NvidiaL4` и `NvidiaL4X1` не дали L4. Рабочая конфигурация прежних Gemma-ноутбуков: `NvidiaL4`, источник `gemma-4-developer-agent`, интернет выключен. По правилам Upgraded Accelerators такие привязанные notebooks имеют доступ к L4×4; квота расходуется по ставке 2×. В нашем запуске не загружается модель Gemma, тесты используют только cuda:0. Python-окружение взято из закреплённого образа прежнего notebook; внешние пакеты по сети не устанавливаются.

Использованы синтетические веса с размерами Llama. Модель, QuantLinear, генерация и PPL пока не подключены. Скорость измеряется на этапе 3. Group size и формат INT4 совместимы с этапом 1.

## Воспроизведение

```bash
python -m pip install -e ".[gpu,test]"
python -m pytest -q
python scripts/run_task2.py --device cuda --large --output results/task2_gpu_validation.json
```

Требуется NVIDIA sm80+, например L4. Для Kaggle: `python scripts/build_kaggle_task2.py`, затем `kaggle kernels push -p kaggle/task2` и скачивание output. Артефакты первого этапа остаются историческими результатами соответствующей версии исходников.

## Источники

- [Triton tiled matmul](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html).
- [Контракт tl.dot](https://triton-lang.org/main/python-api/generated/triton.language.dot.html).
- [Условия доступа к L4](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/upgraded-accelerators).
- [PyTorch CUDA memory statistics](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/cuda/memory.py).

## Повторная проверка доступа к L4

Дата UTC: `2026-11-21T19:57:20.519621+00:00`. В меню ускорителей standalone notebook доступны `None, GPU T4 x2, TPU v5e-8`; L4 не предлагается. Статус запроса версии 6 с `NvidiaL4X1`: `CANCEL_ACKNOWLEDGED`. Это историческая проверка standalone-режима; результат последующего привязанного L4-запуска приведён выше. [Результат проверки](../results/resource_checks/20261121_l4.json).
