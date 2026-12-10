"""Render reports from saved experimental JSON; never substitute estimates."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def save(name, text):
    path = ROOT / "reports" / name
    path.write_text(text.strip() + "\n")
    print(path)


def task3():
    r = read("results/kaggle_task3/task3_benchmark.json")
    assert r["passed"] and len(r["cases"]) == 15
    table = "\n".join(
        f"| {x['name']} | {x['n']} × {x['k']} | {x['m']} | "
        f"{x['baseline']['cuda_ms']['median']:.4f} | {x['quantized']['cuda_ms']['median']:.4f} | {x['speedup']:.3f}× |"
        for x in r["cases"]
    )
    configs = "\n".join(
        f"| {x['name']} | {x['m']} | {x['selected_config']['block_m']}, "
        f"{x['selected_config']['block_n']}, {x['selected_config']['block_k']} | "
        f"{x['selected_config']['num_warps']} | {x['selected_config']['num_stages']} | "
        f"{x['selected_config']['paired']} |"
        for x in r["cases"]
    )
    save(
        "TASK3_REPORT.md",
        f"""
# Этап 3. Скорость BF16 × INT4 против BF16 × BF16

## Результат

Проверены **15 из 15** обязательных сочетаний: пять форм весов Llama и
M = 128, 512, 2048. Все шесть конфигураций кернеля в каждом случае прошли
численную проверку. Перед бенчмарком прошли **57 тестов, без пропусков**.

Ускорения на этих размерах не получилось: отношение времени BF16 к INT4
составило **{min(x['speedup'] for x in r['cases']):.3f}-{max(x['speedup'] for x in r['cases']):.3f}×**.
Значение меньше единицы означает замедление INT4. Экономия хранения весов
при этом сохраняется: 4× для payload и 3,8788× с масштабами.

## Окружение и входы

- Kaggle, одна **NVIDIA L4**, compute capability 8.9. В сессии видны четыре
  карты, но все вычисления идут только на `cuda:0`; распределённого расчёта нет.
- Python 3.12.13, PyTorch 2.10.0+cu128, CUDA runtime 12.8, Triton 3.6.0.
- Веса синтетические: `randn(N,K) * 0.02 → FP16`. Здесь нужны **формы**
  реальных слоёв; загрузка весов модели относится к этапам 4-5.
- X имеет BF16, выход BF16. В нашем кернеле накопление FP32; для baseline
  выключены TF32 и BF16 reduced-precision reduction. Seed: `{r['seed']}`.
- Формат этапа 1: INT4 `[-7,7]`, два веса в INT8, группа 128 вдоль K,
  один FP16-масштаб на группу. Вход W в baseline переводится в BF16.

## Что сравнивается

```text
baseline: torch X_bf16 @ W_bf16.T
INT4:     matmul(X_bf16, Q) → decode/scale только внутри тайлов → BF16 dot
```

В INT4-измерение не входят квантизация, загрузка весов, восстановление полной
матрицы или компиляция. Полная деквантизация используется только в численном
эталоне **до** измерения. Оба метода выделяют выходной тензор внутри вызова.

Разделены две ошибки:

1. **Ошибка реализации:** наш выход против `X @ W_dequant_bf16.T`.
2. **Потери квантизации:** `X @ W_dequant_bf16.T` против `X @ W_bf16.T`.

Максимальная относительная норма ошибки реализации по 15 случаям:
**{max(x['kernel_relative_frobenius'] for x in r['cases']):.8f}**;
максимальная абсолютная ошибка: **{max(x['kernel_max_abs'] for x in r['cases']):.6f}**.
Потери квантизации на этих случайных входах составили
**{min(x['quantization_relative_frobenius'] for x in r['cases']):.4f}-{max(x['quantization_relative_frobenius'] for x in r['cases']):.4f}**
относительной нормы. Это не PPL модели и не оценка её качества.

## Подбор параметров

Есть две реализации: исходная загрузка транспонированного тайла и вариант
`paired`, который загружает INT8-байт один раз вдоль K и восстанавливает
соседние веса через `tl.join`. Обе выполняют `tl.dot` над BF16-тайлами;
смешанная BF16 × INT4 инструкция не предполагается.

Проверены `(BM, BN, BK, warps, stages, paired)`:

```text
(32,  64,  64, 4, 2, False)
(32,  64,  64, 4, 2, True)
(32, 128,  64, 4, 3, True)
(64,  64,  64, 4, 3, True)
(64, 128,  64, 4, 3, True)
(64, 128, 128, 8, 3, True)
```

Для каждого варианта: 5 прогревов и 10 замеров. Затем выбирается минимум
медианы CUDA-времени. **Итоговая таблица использует свежие 30 замеров**
выбранного варианта и 30 замеров baseline, у каждого ещё 5 прогревов.
Подбор не включён в итоговое время и не выполняется при инференсе модели.

Сохраняются CUDA events и синхронизированное wall time, median/min/max/p20/p80.
Ниже показаны медианы CUDA events, миллисекунды. Частоты не фиксировались,
кеши не очищались между повторами, порядок A/B не рандомизировался.
Результат характеризует этот запуск после прогрева, а не все GPU и нагрузки.

| Слой | W: N × K | M | BF16, мс | INT4, мс | BF16 / INT4 |
|---|---:|---:|---:|---:|---:|
{table}

Выбранные конфигурации сохранены в JSON и используются `QuantLinear`
для совпадающих N/K/M:

| Слой | M | BM, BN, BK | warps | stages | paired |
|---|---:|---|---:|---:|---|
{configs}

## Почему меньший размер не дал ускорения

Уменьшился объём хранения W, но кернель дополнительно извлекает полубайты,
восстанавливает знак, читает масштабы и переводит веса в BF16 для dot.
Тайлы W обрабатываются повторно для разных тайлов M. При больших M
обычный BF16 GEMM эффективно использует Tensor Cores, а экономия чтения W
сама по себе не компенсирует дополнительную работу нашей реализации.

Это объяснение устройства алгоритма, **не доказательство конкретного
аппаратного bottleneck**: Nsight-профилирование не проводилось. Размеры
тайлов и шесть вариантов не исчерпывают пространство оптимизаций.
Сам вариант `paired` также не гарантирует выигрыш: исходный кернель
победил в 12 случаях. Вариант `paired` выиграл во всех трёх замерах `lm_head`.

## Воспроизведение и доказательства

```bash
python scripts/run_task3.py --output results/task3_benchmark.json
# Или приватная offline L4-сессия Kaggle:
python scripts/build_kaggle_stages.py benchmark
kaggle kernels push -p kaggle/benchmark
```

Запуск: [Kaggle benchmark v1](https://www.kaggle.com/code/makskhan/llm-int4-project-benchmark/versions/1).
[Сырые результаты](../results/kaggle_task3/task3_benchmark.json),
[JUnit](../results/kaggle_task3/pytest.xml),
[лог](../results/kaggle_task3/console.log).
Manifest исходников: `{r['source']['sha256']}`.
SHA256 каждого файла находятся в JSON; notebook содержит архив именно этой версии.
Последующие модули интеграции не меняют код кернелей, проверенный в этом бенчмарке.

Размеры взяты из [конфигурации Llama, фиксированный revision](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/blob/5a8abab4a5d6f164389b1079fb721cfab8d7126c/config.json).
Основной шаблон тайлов и launch-параметров:
[официальный Triton matmul tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html).
""",
    )


def tasks45():
    base = "results/kaggle_task45/results/"
    r = read(base + "task5_evaluation.json")
    i = read(base + "task4_integration.json")
    assert r["passed"] and i["passed"] and r["mode"] == "evaluate"
    b, q = r["baseline"], r["quantized"]
    manifest = r["assets"]
    assert (
        b["ppl"]["predicted_tokens"]
        == q["ppl"]["predicted_tokens"]
        == manifest["token_count"] - 1
    )
    breakdown = "\n".join(
        f"| `{dtype}` | {size:,} |" for dtype, size in q["storage"]["by_dtype"].items()
    )
    checkpoint = "\n".join(
        f"| `{name}` | {data['bytes']:,} |"
        for name, data in i["checkpoint_files"].items()
    )
    save(
        "TASK4_REPORT.md",
        f"""
# Этап 4. INT4-линейные слои в настоящей Llama

## Результат

В `unsloth/Llama-3.2-1B-Instruct` заменены **{i['replaced_count']} Linear**:
16 блоков × 7 проекций и `lm_head`. Обычных `nn.Linear` в итоговой модели
не осталось. Выполнены полный forward, greedy-генерация с KV-кешем,
сохранение и загрузка весов в новый экземпляр модели.

После загрузки **побитово совпадают** выход первого блока, срез финальных
logits на 128 токенах и все токены генерации. Проверяется отдельными assert,
а не только успешным завершением Python-процесса.

## Путь от исходных весов к выходу

1. Загружается BF16-checkpoint по фиксированному revision
   `{manifest['model_revision']}`. Для attention используется PyTorch SDPA.
2. Для каждого Linear его BF16-веса явно переводятся в FP16. Проверяется,
   что перевод не дал NaN/Inf. Это входной контракт кернеля этапа 1.
3. Собственный Triton-квантизатор создаёт INT8-packed и FP16-scales.
   Они зарегистрированы как **buffers**, исходной полной W у слоя нет.
4. Вход `[..., K]` преобразуется в `[M,K]` без изменения порядка элементов.
   При необходимости reshape может создать континуальную копию активаций.
5. Вызывается собственный `matmul(X, Q)`. Он восстанавливает только текущий
   тайл весов, накапливает FP32 и возвращает BF16. Затем возвращаются исходные
   ведущие размерности. Необязательный BF16-bias прибавляется после matmul.
6. Для N/K/M из бенчмарка применяются сохранённые launch-параметры.
   Для других M, в том числе decode M=1, используется конфигурация по умолчанию;
   онлайн-autotune и полная деквантизация не запускаются.

```python
from llm_int4.linear import replace_linears, save_quantized, load_quantized

# model загружена на GPU в BF16, tuning содержит результаты этапа 3.
replaced = replace_linears(model, tuning=tuning)
save_quantized(model, 'quantized_model', replaced,
               original_tied_embeddings=True)
restored = load_quantized('quantized_model', device='cuda')
```

Реализация рассчитана на **инференс**, без обучения и backward.
Не следует делать `model.bfloat16()` после замены: это изменит FP16-scales.
Для переноса устройства используется `model.to(device='cuda')` без dtype.

## Что происходит с общими embedding / lm_head

Исходный `lm_head.weight` указывает на ту же BF16-таблицу, что и
`model.embed_tokens.weight`; это проверено по адресу хранения.
Входной embedding остаётся BF16. INT4-голова получает отдельную packed-копию,
а `tie_word_embeddings=False` запрещает автоматическое повторное связывание.
Поэтому нельзя считать всю модель как «число параметров × полбайта».

`model_storage` считает уникальные storage тензоров state_dict: общая таблица
в baseline считается один раз. У INT4-модели учитываются также упакованные веса и их масштабы.
Активации, KV-кеш, nonpersistent RoPE-буферы и allocator сюда не входят.

| Модель | Уникальное хранение весов и persistent buffers, байт |
|---|---:|
| BF16 | {b['storage']['unique_storage_bytes']:,} |
| INT4 + масштабы + BF16 embedding/нормы | {q['storage']['unique_storage_bytes']:,} |

Сокращение: **{i['storage_reduction']:.4f}×**.
Разбивка INT4-модели:

| dtype | Байт |
|---|---:|
{breakdown}

Это измеренные размеры тензоров. Ровно 4× относится только к INT4-payload
отдельной матрицы, а не к всей модели или пиковому расходу VRAM.

## Проверки по нарастающей

| Проверка | Что проверено |
|---|---|
| CPU unit tests | Ведущие размерности, bias, buffers, tied embedding, tiny Llama, checkpoint и PPL |
| Реальный `q_proj` | Выход QuantLinear совпал с умножением на те же деквантизованные BF16-веса |
| Первый блок | Выход конечен; посчитана ошибка относительно BF16-блока |
| Вся Llama | Forward при M=128/512/2048, logits всех позиций |
| Генерация | 32 новых токена, greedy, KV-кеш, без перехода на CPU |
| Roundtrip | Новый экземпляр из файлов; побитовое совпадение блока, logits и генерации |

Относительная Frobenius-ошибка реального q_proj против одинаковых весов:
**{i['real_q_proj_error']['relative_frobenius']:.8f}**.
Против исходной BF16-модели на первых 128 токенах:
ошибка первого блока **{i['first_block_error']['relative_frobenius']:.6f}**,
финальных logits последних 8 позиций **{i['final_logits_error']['relative_frobenius']:.6f}**.
Эти две последние величины включают потери квантизации, а не только погрешность кернеля.
Качество на полном корпусе измерено на [этапе 5](TASK5_REPORT.md).

Конвертация всех слоёв заняла **{i['conversion_seconds']:.3f} с** в этом запуске.
Время включает первый запуск/компиляцию квантизатора на этих формах,
перевод BF16 → FP16, проверки и Python-замену модулей. Это одно измерение
конвертации, не бенчмарк прогретого чистого кернеля квантизации.

## Сохранение и загрузка

Свой формат нужен, потому что стандартный `from_pretrained` не знает,
как из произвольных ключей packed/scales восстановить классы QuantLinear.

- `config.json`: архитектура с отключённым связыванием весов.
- `generation_config.json`: исходные настройки генерации.
- `quantization.json`: версия формата, имена/формы слоёв, группы, bias и tuning.
- `quantized_state.pt`: CPU state_dict, затем `torch.load(weights_only=True)`
  и строгое `load_state_dict(strict=True)`.
- Файлы tokenizer сохраняются рядом для самостоятельного использования.

Загрузчик создаёт CPU BF16-шаблон, заменяет Linear пустыми QuantLinear,
загружает state_dict и переносит модель на CUDA. CPU-шаблон выбран, чтобы
корректно создать nonpersistent RoPE-буферы; transient память загрузки
выше размера конечного packed-checkpoint.

| Файл итогового checkpoint | Байт |
|---|---:|
{checkpoint}

Большой checkpoint оставлен в приватных output-файлах
[финального Kaggle-запуска](https://www.kaggle.com/code/makskhan/llm-int4-project-evaluate/versions/1)
в каталоге `quantized_model/`. В Git находятся код, метаданные, SHA256 и результаты;
гигабайты весов в репозиторий не добавлялись. Копия smoke-checkpoint удалена
после проверки, чтобы не хранить второй большой файл.
Финальная сессия получила статус [COMPLETE](../results/kaggle_task45/run_status.json).
Наличие всех восьми файлов и их размеры в удалённом storage подтверждены
[отдельной проверкой](../results/kaggle_task45/checkpoint_receipt.json)
без скачивания гигабайтного checkpoint на локальный компьютер.

Доказательства: [integration JSON](../{base}task4_integration.json),
[GPU JUnit: 76 passed, 0 skipped](../results/kaggle_task45/pytest.xml),
[исходный код](../src/llm_int4/linear.py).
""",
    )
    forward = "\n".join(
        f"| {bf['m']} | {bf['wall_ms']['median']:.3f} | {qt['wall_ms']['median']:.3f} | "
        f"{bf['tokens_per_second']:.1f} | {qt['tokens_per_second']:.1f} | "
        f"{r['comparison']['forward_speedup'][str(bf['m'])]:.3f}× |"
        for bf, qt in zip(b["speed"]["forward"], q["speed"]["forward"])
    )
    memory = "\n".join(
        f"| {bf['m']} | {bf['peak_requested_bytes']/(1024**3):.3f} | {qt['peak_requested_bytes']/(1024**3):.3f} |"
        for bf, qt in zip(b["speed"]["forward"], q["speed"]["forward"])
    )
    bg, qg = b["speed"]["generation"], q["speed"]["generation"]
    save(
        "TASK5_REPORT.md",
        f"""
# Этап 5. Скорость и perplexity модели

## Итог полного прогона

Одна L4, одна и та же Llama и весь тест WikiText-2; BF16 и INT4 запускаются
последовательно. INT4-вариант использует только собственные кернели этапов
1-2, без bitsandbytes, GPTQ, AWQ или runtime Unsloth.

| Показатель | BF16 | Наш INT4 |
|---|---:|---:|
| PPL полного WikiText-2 test | {b['ppl']['perplexity']:.5f} | {q['ppl']['perplexity']:.5f} |
| Средний NLL | {b['ppl']['mean_nll']:.7f} | {q['ppl']['mean_nll']:.7f} |
| Учтено целевых токенов | {b['ppl']['predicted_tokens']:,} | {q['ppl']['predicted_tokens']:,} |
| Уникальные веса + persistent buffers, GiB | {b['storage']['unique_storage_bytes']/(1024**3):.4f} | {q['storage']['unique_storage_bytes']/(1024**3):.4f} |
| Генерация, новых токенов/с | {bg['tokens_per_second']:.2f} | {qg['tokens_per_second']:.2f} |

Изменение PPL: **+{r['comparison']['ppl_absolute_change']:.5f}**,
или **+{r['comparison']['ppl_relative_change']*100:.2f}%**.
Хранение модели уменьшилось в **{r['comparison']['storage_reduction']:.4f}×**.
Измеренная скорость текущей реализации ниже BF16. Задание выполнено как
реализация и сравнение; ускорение и сохранение качества не подменяются
успешным прохождением тестов корректности.

## Точные данные и подготовка текста

- Модель `{manifest['model_id']}`, revision `{manifest['model_revision']}`.
- Данные `{manifest['dataset_id']}`, revision `{manifest['dataset_revision']}`,
  конфигурация `wikitext-2-raw-v1`, split `test`.
- Все **{manifest['text_rows']} строк**, включая пустые, объединены именно
  двумя переводами строки: `"\\n\\n".join(texts)`.
- Токенизатор из того же checkpoint, `add_special_tokens=True`: BOS включён.
  Нет chat template, промпта, фильтрации строк, padding или усечения корпуса.
- Получено **{manifest['token_count']:,} токенов**, предсказываются все,
  кроме самого первого: **{manifest['token_count']-1:,} целей**.
- Предупреждение tokenizer о длине корпуса больше max context не означает
  передачу всего текста модели: модель получает окна длиной не более 2048.

SHA256 подготовленного текста:
`{manifest['files']['wikitext2_test.txt']['sha256']}`.
SHA256 сохранённого тензора токенов:
`{manifest['files']['wikitext2_test_tokens.pt']['sha256']}`.
Модель, токенизатор и входы перед GPU-оценкой проверяются по manifest.

## Как посчитана PPL

```text
window = 2048, stride = 1024, batch = 1, use_cache = False
NLL = сумма -log p(целевой токен | предыдущий контекст в окне)
PPL = exp(NLL / число реально предсказанных токенов)
```

В первом окне hidden-позиции 0..2046 предсказывают токены 1..2047.
Следующее окно начинается с абсолютной позиции 1024: уже оценённый участок
служит контекстом, а новыми целями являются только позиции 2048..3071.
Следующие окна продолжают ту же схему. Короткий хвост учитывается по числу
его токенов, а не как целое равновесное окно. Количество окон: **{len(b['ppl']['windows'])}**.

Реализация хранит абсолютный индекс первой новой цели и отдельно делает
causal shift. Поэтому нет повторного учёта перекрытия, пропущенного токена
на каждой границе и простого усреднения PPL отдельных окон.
Assert проверяет, что итоговый счётчик равен `corpus_length - 1`.

Decoder вычисляет всё окно. Затем `lm_head` обрабатывает выбранные hidden
по **128 позиций**: это независимая проекция словаря, результат которой
не зависит от соседних позиций. Так не создаётся полный FP32-тензор logits
`[2048,128256]`. Для BF16 и INT4 используется один и тот же протокол.
Logits BF16, cross entropy FP32, суммы NLL накапливаются Python float / FP64.
CPU-тест сравнивает chunked-head с полным causal loss маленькой Llama.

Время самого PPL-прохода: BF16 **{b['ppl']['elapsed_seconds']:.2f} с**,
INT4 **{q['ppl']['elapsed_seconds']:.2f} с**. Это диагностическое end-to-end
время с копированием входов, CE и записью прогресса, а не основной
бенчмарк forward.

## Скорость полного forward

Batch 1; первые 128/512/2048 токенов того же корпуса; `use_cache=False`,
`logits_to_keep=0`: финальный `lm_head` рассчитывается **для всех позиций**.
Время включает decoder, нормализации, attention и голову.
Загрузка, квантизация, токенизация и первая компиляция исключены.
По 3 прогрева и 20 повторов. Ниже медиана синхронизированного wall time;
CUDA events и min/max/p20/p80 также сохранены в JSON.

| Токенов | BF16, мс | INT4, мс | BF16 токенов/с | INT4 токенов/с | BF16 / INT4 |
|---|---:|---:|---:|---:|---:|
{forward}

CUDA events окружают вызов целой модели и могут включать простой GPU
между Python-запусками операторов. CUDA Graphs / torch.compile не используются.
Обе модели получают одинаковые условия. Частоты не фиксировались и A/B
порядок не рандомизировался: это замер данной L4-сессии, не универсальный коэффициент.

## Генерация с KV-кешем

Промпт: `{r['generation_prompt']}`, {bg['prompt_tokens']} входных токенов.
`do_sample=False`, `use_cache=True`, batch 1,
**min_new_tokens = max_new_tokens = 32**. Это гарантирует одинаковый объём
работы при различающихся предсказаниях. Один прогрев, пять повторов.
Время включает prefill и все decode-шаги; это не чистый decode throughput.

| Модель | Медиана wall time, мс | Новых токенов/с |
|---|---:|---:|
| BF16 | {bg['wall_ms']['median']:.3f} | {bg['tokens_per_second']:.2f} |
| INT4 | {qg['wall_ms']['median']:.3f} | {qg['tokens_per_second']:.2f} |

Отношение скоростей INT4 / BF16: **{r['comparison']['generation_speedup']:.3f}×**.
Входные/выходные token IDs и тексты сохранены в JSON.
Успешная генерация подтверждает работоспособность KV-cache и M=1;
один текстовый пример не заменяет оценку качества по корпусу.

## Память во время forward

Кроме веса state_dict измерен пик `requested_bytes.all.peak` CUDA allocator
отдельным прогретым вызовом после сброса peak-счётчиков. Это запрошенная
PyTorch память, включая выход, временные активации и веса. Значения
`allocated` и `reserved` сохранены отдельно, потому что округление блоков
и кеш allocator меняют эти числа. Внешние выделения библиотек и полный
процесс VRAM не сводятся к этим метрикам.

| Токенов | BF16 peak requested, GiB | INT4 peak requested, GiB |
|---|---:|---:|
{memory}

Обе модели выполняются последовательно: после baseline освобождается
модель, вызываются GC и empty_cache. До INT4-замеров модель ещё раз
восстанавливается из собственного сохранённого checkpoint.

## Интерпретация и ограничения

- Симметричный round-to-nearest INT4 без calibration / компенсации выбросов
  уменьшил память, но ухудшил PPL. Квантизуются и чувствительные проекции,
  и большая `lm_head`; embedding и нормы сохраняются BF16.
- Потери BF16 → FP16 перед квантизацией входят в измеренный результат;
  отдельная абляция этого преобразования не проводилась.
- Этот проект не реализует GPTQ/AWQ, специальный GEMV для decode,
  Marlin-подобную раскладку весов, CUDA Graphs или архитектурные оптимизации.
  Их возможный выигрыш здесь не измерялся.
- PPL сравнима с другими работами только при том же tokenizer, BOS,
  подготовке текста, окне, шаге и подсчёте целей. Это instruct-модель;
  результат не следует сравнивать напрямую с чужим base-checkpoint.
- Короткий smoke-прогон использовал 4096 токенов и сохранён отдельно.
  **Все итоговые числа выше взяты из полного evaluate, не из smoke.**

## Воспроизведение и артефакты

```bash
# 1. CPU notebook: публичные веса/данные + offline wheels.
kaggle kernels push -p kaggle/assets
# 2. Дождаться COMPLETE assets и benchmark; затем проверка интеграции.
python scripts/build_kaggle_stages.py smoke
kaggle kernels push -p kaggle/smoke
# 3. Полный протокол, оба варианта модели последовательно.
python scripts/build_kaggle_stages.py evaluate
kaggle kernels push -p kaggle/evaluate
# Прямой запуск внутри Kaggle с прикреплёнными assets и benchmark JSON:
python scripts/run_task45.py --mode evaluate --assets /path/to/llm_int4_assets \\
  --output-dir /path/to/results
python scripts/write_task345_reports.py
```

GPU runner ищет `task3_benchmark.json` в `/kaggle/input`: это обвязка Kaggle.
Сами `QuantLinear`, `replace_linears`, сохранение/загрузка и `perplexity`
не зависят от Kaggle и вызываются напрямую на другой поддерживаемой NVIDIA GPU;
`replace_linears(model, tuning=json.load(...))` принимает обычный словарь.
Окружение: Python 3.12.13, PyTorch 2.10.0+cu128, Triton 3.6.0,
Transformers 4.57.6, SDPA, TF32=False, BF16 reduced-precision reduction=False.
GPU-job offline; CPU-preparation с интернетом не расходует GPU.
Используется бесплатная L4-сессия, привязанная к соревнованию Gemma,
с тем же pinned image; квота списывается по ставке 2×, работает одна карта.

Финальный запуск: [Kaggle evaluate v1](https://www.kaggle.com/code/makskhan/llm-int4-project-evaluate/versions/1).
[Полный JSON](../{base}task5_evaluation.json),
[baseline PPL по окнам](../{base}baseline_ppl.json),
[INT4 PPL по окнам](../{base}quantized_ppl.json),
[JUnit](../results/kaggle_task45/pytest.xml),
[лог](../results/kaggle_task45/console.log).
Manifest исходников финального запуска: `{r['source']['sha256']}`.
Версии, seed, SHA256 входов и всех исходных файлов сохранены в JSON.
Тексты отчётов сгенерированы из этих результатов командой
`python scripts/write_task345_reports.py`.

Источники: [датасет WikiText](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md),
[методика PPL](https://huggingface.co/docs/transformers/v4.57.1/en/perplexity),
[код Llama в Transformers 4.57.6](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py).
""",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-only", action="store_true")
    args = p.parse_args()
    task3()
    if not args.benchmark_only:
        tasks45()
