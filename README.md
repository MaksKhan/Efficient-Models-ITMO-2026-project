# INT4-квантизация весов LLM на Triton

Собственные кернели FP16 → INT4 и BF16 × INT4, квантизованный Linear и
инференс `unsloth/Llama-3.2-1B-Instruct`. Код содержит комментарии к упаковке,
тайлам, замене общих весов, сохранению модели и подсчёту perplexity.

## Задание и результаты

| Этап | Результат | Подробный отчёт |
|---|---|---|
| 1. Квантизация и упаковка | Kaggle T4: 37 тестов, 23 матрицы; payload 4×, с масштабами 3,8788× | [Этап 1](reports/TASK1_REPORT.md) |
| 2. BF16 × INT4 | Kaggle L4: 57 тестов, 30 случаев; BF16 Tensor Cores, FP32 accumulation | [Этап 2](reports/TASK2_REPORT.md) |
| 3. Сравнение matmul | Все 15 сочетаний форм и M; шесть конфигураций; текущий INT4 медленнее BF16 | [Этап 3](reports/TASK3_REPORT.md) |
| 4. Настоящая Llama | Заменены все 113 Linear, включая lm_head; forward, генерация, checkpoint roundtrip | [Этап 4](reports/TASK4_REPORT.md) |
| 5. Скорость и PPL | Полный WikiText-2 test, 289 076 целевых токенов; измерены обе модели | [Этап 5](reports/TASK5_REPORT.md) |

Итоговые числа: **PPL 11.637 → 15.300 (+31.48%); хранение модели 2,302 → 1,083 GiB (2,126× меньше)**

Корректность кернеля, потери качества и скорость — отдельные результаты.
INT4-код работает, но ускорение не получилось: упаковка экономит память,
а восстановление BF16-тайлов и текущая схема matmul добавляют вычисления.

[Исходный согласованный план](LLM_INT4_PROJECT_PLAN.md) сохранён как документ
начала проекта. Актуальные результаты и решения о доступе к GPU находятся
в отчётах. Для этапов 2–5 действительно использована L4, без эмуляции BF16 на T4.

## Как устроен проект

```text
W_fp16 [N,K]
  → Triton: масштабы, округление, упаковка
  → Q: INT8 [N,ceil(K/2)] + FP16 scales [N,ceil(K/128)]

X_bf16 [M,K] + Q
  → Triton: загрузка тайлов, INT4 decode, scale, BF16 dot, FP32 accumulator
  → Y_bf16 [M,N]

Llama Linear → QuantLinear → тот же matmul
  → forward / генерация / WikiText-2 PPL
```

В группе 128 весов: симметричные значения `[-7,7]`, один масштаб FP16.
Чётный вес лежит в младшем полубайте INT8, нечётный — в старшем.
Сохраняется исходная форма для обработки нечётной ширины и неполной группы.
Полная восстановленная W в production matmul не создаётся.

Для 128 весов FP16 требует 256 байт, INT4-payload — 64, масштаб — ещё 2:
**4× без масштабов и 256/66 ≈ 3,8788× с масштабами**.
Вся Llama сжимается в **2,1259×**: входной embedding и нормы остаются BF16,
а ранее общий с embedding `lm_head` получает отдельную INT4-копию.

## Быстрый пример кернелей

```python
import torch
from llm_int4 import quantize, matmul

W = torch.randn((512, 2048), device="cuda", dtype=torch.float16)
Q = quantize(W)
X = torch.randn((128, 2048), device="cuda", dtype=torch.bfloat16)
Y = matmul(X, Q)  # [128, 512], BF16
print(Q.storage_bytes())
```

Для проверки есть `quantize_reference`, `unpack_int4`, `dequantize_reference`
и `matmul_reference`. Они отделены от production-пути; CPU-эталон не выдаётся
за исполнение Triton. BF16 matmul требует NVIDIA CC >= 8.0.

## Подключение к модели и checkpoint

```python
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from llm_int4.linear import replace_linears, save_quantized, load_quantized

# Воспроизводимый эксперимент использует заранее скачанный revision в assets/model.
model = AutoModelForCausalLM.from_pretrained(
    "assets/model", local_files_only=True, torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
).to("cuda").eval()
with open("results/kaggle_task3/task3_benchmark.json") as f:
    tuning = json.load(f)
replaced = replace_linears(model, tuning=tuning)
save_quantized(model, "quantized_model", replaced, original_tied_embeddings=True)
restored = load_quantized("quantized_model", device="cuda")
```

Квантизация выполняется один раз. Вход `QuantLinear` — BF16 `[...,K]`;
упакованные веса и FP16-scales зарегистрированы как buffers. Это инференс,
без обучения. После замены не вызывай `.bfloat16()` на всей модели: это
перекрасит и масштабы FP16. Для переноса используй `.to(device="cuda")`.

Свой checkpoint содержит архитектуру, описание QuantLinear, tuning,
CPU state_dict и generation config. Стандартный HF `from_pretrained`
самостоятельно не восстановит произвольные QuantLinear-модули.
Итоговый checkpoint и tokenizer лежат в `quantized_model/` среди output-файлов
[приватного финального Kaggle-запуска](https://www.kaggle.com/code/makskhan/llm-int4-project-evaluate/versions/1).
Большие веса в Git не добавлялись; размеры и SHA256 сохранены в отчёте.

## Окружение и проверки

Фактическое окружение этапов 2–5: **Python 3.12.13, PyTorch 2.10.0+cu128,
Triton 3.6.0, NVIDIA L4 (sm89)**. Для модели — Transformers **4.57.6**, SDPA.
Видны четыре карты, но весь проект использует только `cuda:0`.
Платные ресурсы не использовались.

```bash
# На Linux с подходящим NVIDIA GPU и совместимой CUDA-сборкой PyTorch:
python -m pip install torch==2.10.0 triton==3.6.0
python -m pip install -e '.[gpu,test,model]'
python -m pytest -q

# Проверки первых двух этапов на GPU:
python scripts/run_task1.py --device cuda --large --output results/task1_local.json
python scripts/run_task2.py --device cuda --large --output results/task2_local.json

# Отдельные matmul и подбор параметров:
python scripts/run_task3.py --output results/task3_local.json
```

Последний GPU-прогон: **76 passed, 0 skipped**.
Локально на CPU: **52 passed, 24 GPU-теста skipped**; CPU-тесты не заменяют GPU.
CPU-проверка запускается без Triton: `pip install -e '.[test,model]'`, затем pytest.
Для необязательных tiny-Llama тестов нужен extra `model`.

## Как повторить на Kaggle

1. Запустить `kaggle/assets/`: CPU с интернетом готовит публичные веса,
   полный WikiText-2 test, токены и offline wheels. Версии модели/датасета
   закреплены по commit, входы хешируются.
2. Запустить `kaggle/benchmark/`: offline L4, тесты и 15 матричных бенчмарков.
3. После COMPLETE обоих входных notebook запустить `kaggle/smoke/`:
   4096 токенов, все Linear, checkpoint, генерация.
4. Затем `kaggle/evaluate/`: полный протокол BF16 и INT4 последовательно,
   20 повторов forward и 5 генерации, полный PPL.

```bash
kaggle kernels push -p kaggle/assets
python scripts/build_kaggle_stages.py benchmark
kaggle kernels push -p kaggle/benchmark
# Дождаться COMPLETE assets и benchmark:
python scripts/build_kaggle_stages.py smoke
kaggle kernels push -p kaggle/smoke
# Дождаться успешного smoke:
python scripts/build_kaggle_stages.py evaluate
kaggle kernels push -p kaggle/evaluate
```

`kernels push` запускает вычисления. У GPU-notebook интернет отключён;
assets и benchmark подключаются через `kernel_sources`. Метаданные настроены
на аккаунт `makskhan`; в другом аккаунте нужно заменить id и ссылки на inputs.
L4 получена в сессии с привязкой к `gemma-4-developer-agent`, с pinned image
прежних экспериментов; квота бесплатных GPU расходуется по ставке 2×.
Gemma не загружается, отправки решения в соревнование нет.

Скрипт `run_task45.py` — обвязка Kaggle с поиском tuning в `/kaggle/input`.
Ядро проекта переносимо: на другой NVIDIA GPU функции `replace_linears`,
`save_quantized`, `load_quantized` и `perplexity` принимают обычные модели,
пути и тензоры, а `tuning` — обычный словарь.

## Где смотреть код и результаты

| Файл / каталог | Назначение |
|---|---|
| [format.py](src/llm_int4/format.py) | Контракт packed INT4, формы и размер хранения |
| [reference.py](src/llm_int4/reference.py) | Независимый PyTorch-эталон |
| [kernels.py](src/llm_int4/kernels.py), [quantize.py](src/llm_int4/quantize.py) | Triton-квантизация и API |
| [matmul_kernel.py](src/llm_int4/matmul_kernel.py), [matmul.py](src/llm_int4/matmul.py) | Два варианта matmul и launch config |
| [linear.py](src/llm_int4/linear.py) | QuantLinear, все Linear, память и checkpoint |
| [evaluation.py](src/llm_int4/evaluation.py) | PPL: causal shift, окна, взвешивание, chunked head |
| [run_task3.py](scripts/run_task3.py) | Matmul benchmark и шесть конфигураций |
| [run_task45.py](scripts/run_task45.py) | Настоящая модель, скорость, roundtrip и полный PPL |
| [tests/](tests/) | Края матриц, память, kernel oracle, интеграция и подсчёт PPL |
| [results/kaggle_task3/](results/kaggle_task3/) | Все 15 matmul, JUnit, лог, SHA256 |
| [results/kaggle_smoke/](results/kaggle_smoke/) | Короткая проверка интеграции |
| [results/kaggle_task45/](results/kaggle_task45/) | Полный эксперимент, PPL по окнам, JUnit, лог |

PPL: весь `wikitext-2-raw-v1/test`, строки соединены `"\n\n"`, BOS включён,
без chat template. Окно 2048, шаг 1024; каждая целевая позиция учтена один раз.
Для обеих моделей голова считается кусками по 128 позиций, CE в FP32,
накопление NLL в FP64. Отдельный speed-forward считает logits всех позиций.

```bash
# Проверить готовые артефакты и совпадение текущего кода с GPU-архивом:
python scripts/verify_results.py
# Пересоздать три отчёта строго из сохранённых JSON:
python scripts/write_task345_reports.py
```

В JSON находятся полные версии окружения, seed, SHA256 входов и исходников,
сырые варианты tuning, статистики времени и результаты по окнам PPL.
Ограничения и интерпретация отрицательного результата по скорости подробно
описаны в отчётах этапов 3 и 5.
