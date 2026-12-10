# INT4-квантизация весов Llama на Triton

На одной NVIDIA L4 квантизация всех 113 линейных слоёв Llama-3.2-1B-Instruct сократила память под веса и буферы на **53%**. Модель стала медленнее, а perplexity на WikiText-2 выросла на **31,48%**.

| Метрика | BF16 | INT4 |
|---|---:|---:|
| Веса и сохраняемые буферы, ГиБ | 2,302 | 1,083 |
| Пиковая память по данным аллокатора PyTorch, forward на 2048 токенах, ГиБ | 2,807 | 1,588 |
| Forward на 2048 токенах, мс | 135,34 | 413,00 |
| Генерация, новых токенов/с | 57,01 | 34,95 |
| Perplexity на WikiText-2 test | 11,637 | 15,300 |

Batch size равен 1. Время greedy-генерации включает обработку промпта и выдачу 32 новых токенов с KV-кешем. [Презентация](ITMO_Efficient_NN_project.pdf) · [Итоговый отчёт](reports/PROJECT_REPORT.md) · [Исходные замеры](results/kaggle_task45/results/task5_evaluation.json)

## Быстрый пример кернелей

- [Вызовы quantize и matmul в бенчмарке с PyTorch](scripts/run_task3.py)
- [Упаковка двух весов INT4 в байт и расчёт масштаба группы](src/llm_int4/kernels.py)
- [Умножение BF16 × INT4 с деквантизацией внутри тайла](src/llm_int4/matmul_kernel.py)

## Подключение к модели и checkpoint

- [Замена Linear на QuantLinear, сохранение и загрузка модели](src/llm_int4/linear.py)
- [Замена слоёв Llama, загрузка checkpoint и генерация](scripts/run_task45.py)
- [Состав checkpoint и расположение весов](reports/TASK4_REPORT.md)

## Как повторить на Kaggle

Финальный замер проведён на NVIDIA L4 с PyTorch 2.10.0+cu128, Triton 3.6.0 и Transformers 4.57.6. [Зависимости проекта](pyproject.toml)

1. Подготовить [веса модели и токены WikiText-2](kaggle/assets/). Независимо от этого можно запустить [бенчмарк matmul](kaggle/benchmark/).
2. С обоими результатами выполнить [короткую проверку на 4096 токенах](kaggle/smoke/), затем [полную оценку](kaggle/evaluate/).

В каталогах Kaggle сохранены скрипты тех запусков, из которых получены [результаты](results/). Для запуска изменённых исходников нужно сначала собрать скрипт нужного этапа. [Сборка для Kaggle](scripts/build_kaggle_stages.py) · [Методика замеров и команды запуска](reports/TASK5_REPORT.md)
