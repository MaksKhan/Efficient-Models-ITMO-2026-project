# Мини-отчёт: задание 1 — FP16 → INT4 и упаковка в INT8

## Объём работы

Реализован собственный Triton-кернель и эталон на PyTorch. Вход — конечная FP16-матрица `[N, K]`; выход — INT8-контейнеры с двумя INT4-весами в байте и FP16-масштабы групп. Этапы 2–5, инференс модели и perplexity в эту работу не входят.

## Алгоритм и интерфейс

Группа по умолчанию — 128 весов строки. `amax` и деление вычисляются в FP32. Масштаб `max(amax / 7, 2**-24)` округляется в FP16; для нулевой группы масштаб равен 1. Затем `q = clamp(round_even(w_fp32 / scale_saved_fp32), -7, 7)`. В Triton используются `tl.div_rn` и `libdevice.nearbyint`.

Чётный вес хранится в младшей тетраде, нечётный — в старшей: `(q_even & 15) | ((q_odd & 15) << 4)`. Знаковый INT8 — контейнер битов; при восстановлении тетрады расширяются со знаком. Последний отсутствующий вес при нечётной ширине равен нулю.

`PackedInt4(packed, scales, shape, group_size)` не удерживает исходные FP16-веса. Одна Triton-программа обрабатывает до восьми групп строки. Strides входа учитываются, поэтому копия неконтинуальной матрицы не требуется.

## Память

На 128 весов исходный FP16 занимает 256 байт, packed INT4 — 64 байта, FP16-масштаб — 2 байта. Упакованные значения дают **ровно 4×**, веса вместе с масштабами — **3,878787…×**. Для нечётной ширины и неполных групп учитывается padding. Проверяется реальный размер tensor storage. Память CUDA allocator, исходная матрица и временные буферы не выдаются за размер сохранённого представления.

## Локальные CPU-проверки

Статус: **PASS**, 18 проверочных матриц. Дата UTC: `2026-11-20T15:02:04.158837+00:00`.
Pytest: 27 passed, 10 skipped, 0 failures, 0 errors.

- Python: `3.12.7 | packaged by Anaconda, Inc. | (main, Oct  4 2024, 08:22:19) [Clang 14.0.6 ]`.
- PyTorch: `2.9.0`; Triton: `None`; CUDA runtime: `None`.
- Устройство: `cpu`.
- Seed: `20261120`.
- SHA256 набора исходников: `8db74160e8923c2739800d203d6d493fc40bf3c0735e23893faa0ca17dc963e6`.
- Исходный JSON: [task1_cpu_validation.json](../results/task1_cpu_validation.json).

Это проверка PyTorch-эталона и инвариантов; Triton на CPU не запускался.


## GPU-проверки Kaggle

Ещё не выполнено. Подготовлен standalone запуск; результатов GPU пока нет.

## Воспроизведение

```bash
python -m pytest tests/test_reference.py tests/test_gpu.py -q
python scripts/run_task1.py --device cuda --large --output results/task1_gpu_validation.json
```

Для Kaggle: `python scripts/build_kaggle.py`; затем запуск папки `kaggle/task1` и скачивание результатов в `results/kaggle`. Подробные команды и настройки окружения находятся в [README](../README.md). Архив исходников проверяется по SHA256 перед исполнением.

## Ограничения

- Использованы синтетические матрицы, включая формы всех Linear Llama. Реальные веса Llama и WikiText-2 для задания 1 не требуются.
- Граница ошибки квантизации проверяется отдельно от точного совпадения кернеля с эталоном.
- Ускорение matmul, качество модели и четырёхкратное уменьшение всей VRAM не заявляются.
- Для T4 подготовлен совместимый стек PyTorch 2.5.1 / Triton 3.1.0; фактическое GPU-окружение приводится только из артефакта запуска. Для последующих BF16-этапов основная цель — L4.

## Источники

- [Triton precise division](https://triton-lang.org/main/python-api/generated/triton.language.div_rn.html).
- [Triton libdevice](https://triton-lang.org/main/getting-started/tutorials/07-extern-functions.html).
- [PyTorch round](https://docs.pytorch.org/docs/stable/generated/torch.round.html).
- [Конфигурация Llama](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/blob/main/config.json).
