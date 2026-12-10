"""Write a concise task 2 report from recorded checks, never inferred results."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def junit(path):
    root = ET.parse(path).getroot()
    suites = list(root.iter('testsuite'))
    totals = {k: sum(int(s.get(k, 0)) for s in suites) for k in ['tests', 'failures', 'errors', 'skipped']}
    return f"{totals['tests']-totals['failures']-totals['errors']-totals['skipped']} passed, {totals['skipped']} skipped, {totals['failures']} failures, {totals['errors']} errors"


def main():
    cpu = json.loads((ROOT/'results/task2_cpu_validation.json').read_text())
    folder = ROOT/'results/kaggle_task2'
    gpu_path = folder/'task2_gpu_validation.json'
    gpu = json.loads(gpu_path.read_text()) if gpu_path.is_file() else None
    lines = [
        '# Задание 2. BF16 × INT4', '',
        '## Реализация', '',
        '`Y = matmul(X_bf16, Q)` принимает `[M,K]` и `PackedInt4` с исходной формой `[N,K]`; возвращает BF16 `[M,N]`. Формат первого этапа сохранён: два знаковых INT4 в INT8, FP16 scale на группу из 128 весов строки.', '',
        'Одна Triton-программа вычисляет тайл выхода: загружает блок X, извлекает нужные тетрады W, расширяет знак, умножает на FP16 scales в FP32 и округляет веса в BF16. Кернель накапливает результат в FP32 и сохраняет его в BF16. Маски обрабатывают края M/N/K, strides X передаются явно. Полной восстановленной матрицы и отдельного буфера деквантизации в рабочем кернеле нет.', '',
        'Для NVIDIA sm80+ реализован `tl.dot` с BF16 operands и Tensor Cores: BM=16 для M≤16, иначе 32; BN=64, BK=64, 4 warps, 2 stages. Автотюнинг и сравнение скорости относятся к следующему этапу.', '',
        'Рабочий кернель требует sm80+ с нативным BF16. На T4 он выдаёт ошибку о неподдерживаемом GPU. BF16 не заменяется на FP16 или программную эмуляцию.', '',
        '## Метод проверки', '',
        'Эталон: `BF16(X.float() @ BF16(dequantize(Q)).float().T)`, TF32 отключён. Допуск сравнения кернеля с эталоном: atol=0.002, rtol=0.01. Это численная ошибка вычисления. Отдельно считается относительная ошибка Фробениуса между эталоном на Q и результатом на исходных BF16-весах. Эта разница характеризует ошибку квантизации.', '',
        'Подготовлены pytest-тесты на аналитически известный результат, M=1, нечётные размеры и хвосты, group_size=2/128/256/1024, входы со strides, нулевые веса и BF16-активации вне диапазона FP16. Проверяются Q от PyTorch и от Triton-квантизатора.', '',
        'После прогрева сравнивается дополнительная requested-память при вызове с размером выхода (допуск 4096 байт). Allocated-память сохраняется отдельно: caching allocator может выдать блок крупнее запрошенного тензора. Это проверка рабочего кернеля; эталон восстанавливает полные веса и измеряется отдельно.', '',
        '## Локальная проверка', '',
        f"CPU: {junit(ROOT/'results/task2_cpu_pytest.xml')}. Эталон проверен на {cpu['case_count']} малых матрицах; Triton на CPU не выполнялся.", '',
        '## Фактическая GPU-проверка', '',
    ]
    if gpu:
        assert gpu['passed'] and gpu['native_bf16_tensorcore_executed']
        assert all(c['triton_executed'] and c['passed'] for c in gpu['cases'])
        env = gpu['environment']
        receipt = json.loads((folder/'download_receipt.json').read_text())
        lines += [
            f"**PASS**: {gpu['case_count']} случаев; pytest: {junit(folder/'task2_pytest.xml')}.", '',
            f"GPU: `{env['gpu']}`, CC `{env['compute_capability']}`. Python `{env['python'].splitlines()[0]}`, PyTorch `{env['torch']}`, Triton `{env['triton']}`, CUDA `{env['cuda_runtime']}`.", '',
            f"Backend фактического запуска: **{gpu['backend']}**. Выполнение нативного BF16 Tensor Core пути: **{gpu['native_bf16_tensorcore_executed']}**. Дата UTC: `{gpu['created_at_utc']}`.", '',
            f"[Kaggle notebook](https://www.kaggle.com/code/makskhan/llm-int4-project-task2-validation), версия {receipt['observed_version']}; [JSON](../results/kaggle_task2/task2_gpu_validation.json), [JUnit](../results/kaggle_task2/task2_pytest.xml), [лог](../results/kaggle_task2/llm-int4-project-task2-validation.log), [receipt](../results/kaggle_task2/download_receipt.json).", '',
            f"SHA256 исходников: `{gpu['source']['sha256']}`.", '',
            '| Форма W | Проверенные M | Max abs ошибка кернеля | Max относительная ошибка кернеля | Ошибка квантизации, диапазон |',
            '|---|---|---:|---:|---:|',
        ]
        for name in ['q_o_proj', 'k_v_proj', 'gate_up_proj', 'down_proj', 'lm_head']:
            cases = [c for c in gpu['cases'] if c['name'].startswith('llama_'+name+'_')]
            lines.append(f"| {cases[0]['w_shape']} | {', '.join(str(c['x_shape'][0]) for c in cases)} | {max(c['kernel_max_abs_error'] for c in cases):.7g} | {max(c['kernel_relative_frobenius_error'] for c in cases):.7g} | {min(c['quantization_relative_frobenius_error'] for c in cases):.5f}-{max(c['quantization_relative_frobenius_error'] for c in cases):.5f} |")
        extras = [c['kernel_peak_extra_requested_bytes'] - c['output_bytes'] for c in gpu['cases']]
        rounding = [c['kernel_peak_extra_allocated_bytes'] - c['kernel_peak_extra_requested_bytes'] for c in gpu['cases']]
        lines += ['', f"Максимальный requested-расход сверх размера выхода: {max(extras)} байт (порог 4096). "
                  f"Максимальная разница allocated/requested: {max(rounding)} байт. "
                  "Ранее проверка по allocated-байтам ошибочно считала округление блока аллокатора отдельным рабочим буфером; исправлена методика проверки, сам matmul-кернель не менялся.", '']
    else:
        lines += ['GPU-результат пока отсутствует; готовность кернеля на GPU не заявляется.', '']
    lines += [
        '## Ресурсы и ограничения', '',
        'Ранние standalone-запросы Kaggle `NvidiaL4` и `NvidiaL4X1` не дали L4. Рабочая конфигурация прежних Gemma-ноутбуков: `NvidiaL4`, источник `gemma-4-developer-agent`, интернет выключен. По правилам Upgraded Accelerators такие привязанные notebooks имеют доступ к L4×4; квота расходуется по ставке 2×. В нашем запуске не загружается модель Gemma, тесты используют только cuda:0. Python-окружение взято из закреплённого образа прежнего notebook; внешние пакеты по сети не устанавливаются.', '',
        'Использованы синтетические веса с размерами Llama. Модель, QuantLinear, генерация и PPL пока не подключены. Скорость измеряется на этапе 3. Group size и формат INT4 совместимы с этапом 1.', '',
        '## Воспроизведение', '',
        '```bash\npython -m pip install -e ".[gpu,test]"\npython -m pytest -q\npython scripts/run_task2.py --device cuda --large --output results/task2_gpu_validation.json\n```', '',
        'Требуется NVIDIA sm80+, например L4. Для Kaggle: `python scripts/build_kaggle_task2.py`, затем `kaggle kernels push -p kaggle/task2` и скачивание output. Артефакты первого этапа остаются историческими результатами соответствующей версии исходников.', '',
        '## Источники', '',
        '- [Triton tiled matmul](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html).',
        '- [Контракт tl.dot](https://triton-lang.org/main/python-api/generated/triton.language.dot.html).',
        '- [Условия доступа к L4](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/upgraded-accelerators).',
        '- [PyTorch CUDA memory statistics](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/cuda/memory.py).',
    ]
    resource_path = ROOT / 'results/resource_checks/20261121_l4.json'
    if resource_path.is_file():
        resource = json.loads(resource_path.read_text())
        lines += [
            '', '## Повторная проверка доступа к L4', '',
            f"Дата UTC: `{resource['checked_at_utc']}`. В меню ускорителей standalone notebook доступны "
            f"`{', '.join(resource['ui_accelerator_options'])}`; L4 не предлагается. "
            f"Статус запроса версии {resource['version']} с `{resource['requested_shape']}`: "
            f"`{resource['after'].get('status', 'QUEUED')}`. "
            "Это историческая проверка standalone-режима; результат последующего привязанного L4-запуска приведён выше. "
            "[Результат проверки](../results/resource_checks/20261121_l4.json).", '',
        ]
    path = ROOT/'reports/TASK2_REPORT.md'
    path.write_text('\n'.join(lines).rstrip()+'\n')
    print(path)


if __name__ == '__main__':
    main()
