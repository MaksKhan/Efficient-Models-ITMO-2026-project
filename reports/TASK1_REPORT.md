# Задание 1. FP16 → INT4 и упаковка в INT8

## Объём работы

Реализован собственный Triton-кернель и эталон на PyTorch. Кернель принимает FP16-матрицу `[N, K]` с конечными значениями и возвращает упакованные веса (по два в байте) и масштабы групп в FP16. Этапы 2-5, инференс модели и perplexity в эту работу не входят.

## Алгоритм и интерфейс

По умолчанию в группе 128 весов одной строки. `amax` и деление вычисляются в FP32. Масштаб `max(amax / 7, 2**-24)` округляется в FP16; для нулевой группы масштаб равен 1. Затем `q = clamp(round_even(w_fp32 / scale_saved_fp32), -7, 7)`. В Triton используются `tl.div_rn` и `libdevice.nearbyint`.

Чётный вес хранится в младшей тетраде, а нечётный занимает старшую: `(q_even & 15) | ((q_odd & 15) << 4)`. В INT8 хранятся биты двух весов. При распаковке знак каждого веса восстанавливается отдельно. Последний отсутствующий вес при нечётной ширине равен нулю.

`PackedInt4(packed, scales, shape, group_size)` не удерживает исходные FP16-веса. Одна Triton-программа обрабатывает до восьми групп строки. Strides входа учитываются, поэтому копия неконтинуальной матрицы не требуется.

## Память

Группа из 128 весов занимает 256 байт в FP16. После упаковки остаются 64 байта весов и 2 байта масштаба. Это даёт сжатие **4×** для весов и **3,8788×** с учётом масштаба. Для нечётной ширины и неполных групп учитывается padding. Проверяется реальный размер tensor storage. Память CUDA allocator, исходная матрица и временные буферы не выдаются за размер сохранённого представления.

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

Статус: **PASS**, 23 проверочных матриц. Дата UTC: `2026-11-20T22:57:35.522048+00:00`.
Pytest: 37 passed, 0 skipped, 0 failures, 0 errors.

- Python: `3.12.3 (main, Aug 31 2026, 10:18:26) [GCC 13.3.0]`.
- PyTorch: `2.5.1+cu124`; Triton: `3.1.0`; CUDA runtime: `12.4`.
- Устройство: `Tesla T4`.
- Seed: `20261120`.
- SHA256 набора исходников: `8db74160e8923c2739800d203d6d493fc40bf3c0735e23893faa0ca17dc963e6`.
- Исходный JSON: [task1_gpu_validation.json](../results/kaggle/task1_gpu_validation.json).

Запуск: [Kaggle notebook](https://www.kaggle.com/code/makskhan/llm-int4-project-task1-validation), версия 2. [Receipt загрузки](../results/kaggle/download_receipt.json), [JUnit](../results/kaggle/task1_pytest.xml), [лог](../results/kaggle/llm-int4-project-task1-validation.log). SHA256 исходников и архива совпали с локальным кодом. Использовано одно устройство `cuda:0`.

Для каждой матрицы проверены точное совпадение packed bytes и FP16-масштабов с PyTorch, знаки, диапазон INT4, нулевой padding, конечность восстановления и ошибка не более 0,50001 масштаба.

| Случай | Форма W | Ошибки байтов / масштабов | MAE | RMSE | Max abs error | Packed / total compression |
|---|---|---:|---:|---:|---:|---:|
| llama_q_o_proj | [2048, 2048] | 0 / 0 | 0.002004237 | 0.002345562 | 0.007202148 | 4.0000× / 3.8788× |
| llama_k_v_proj | [512, 2048] | 0 / 0 | 0.00200275 | 0.002343834 | 0.006729126 | 4.0000× / 3.8788× |
| llama_gate_up_proj | [8192, 2048] | 0 / 0 | 0.002004799 | 0.002345995 | 0.007751465 | 4.0000× / 3.8788× |
| llama_down_proj | [2048, 8192] | 0 / 0 | 0.002004981 | 0.002346356 | 0.007766724 | 4.0000× / 3.8788× |
| llama_lm_head | [128256, 2048] | 0 / 0 | 0.002004306 | 0.002345435 | 0.008361816 | 4.0000× / 3.8788× |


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
- Для T4 подготовлен совместимый стек PyTorch 2.5.1 / Triton 3.1.0; фактическое GPU-окружение приводится только из артефакта запуска. Для следующих этапов с BF16 выбрана L4.

## Источники

- [Triton precise division](https://triton-lang.org/main/python-api/generated/triton.language.div_rn.html).
- [Triton libdevice](https://triton-lang.org/main/getting-started/tutorials/07-extern-functions.html).
- [PyTorch round](https://docs.pytorch.org/docs/stable/generated/torch.round.html).
- [Конфигурация Llama](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/blob/main/config.json).
