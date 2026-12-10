"""Generate a short Russian report from actual CPU/GPU artifacts."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def pytest_summary(path):
    if not path.is_file():
        return "JUnit-артефакт отсутствует."
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    totals = {name: sum(int(s.attrib.get(name, 0)) for s in suites) for name in ["tests", "failures", "errors", "skipped"]}
    passed = totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"]
    return f"{passed} passed, {totals['skipped']} skipped, {totals['failures']} failures, {totals['errors']} errors."


def result_section(title, result, artifact, junit):
    if result is None:
        return f"## {title}\n\nЕщё не выполнено. Подготовлен standalone запуск; результатов GPU пока нет.\n"
    env = result["environment"]
    if "GPU" in title:
        if env["device"] != "cuda" or not all(c["triton_executed"] for c in result["cases"]):
            raise ValueError("GPU artifact does not prove actual Triton execution")
    status = "PASS" if result["passed"] else "FAIL"
    text = [
        f"## {title}", "",
        f"Статус: **{status}**, {result['case_count']} проверочных матриц. Дата UTC: `{result['created_at_utc']}`.",
        f"Pytest: {pytest_summary(junit)}", "",
        f"- Python: `{env['python'].splitlines()[0]}`.",
        f"- PyTorch: `{env['torch']}`; Triton: `{env['triton']}`; CUDA runtime: `{env['cuda_runtime']}`.",
        f"- Устройство: `{env.get('gpu', env['device'])}`.",
        f"- Seed: `{result['seed']}`.",
        f"- SHA256 набора исходников: `{result['source']['sha256']}`.",
        f"- Исходный JSON: [{artifact.name}](../{artifact.relative_to(ROOT)}).", "",
    ]
    if env["device"] == "cpu":
        text += ["Это проверка PyTorch-эталона и инвариантов; Triton на CPU не запускался.", ""]
    else:
        receipt = read_json(ROOT / "results/kaggle/download_receipt.json") or {}
        version = receipt.get("observed_version", "не зафиксирована")
        text += [
            f"Запуск: [Kaggle notebook](https://www.kaggle.com/code/makskhan/llm-int4-project-task1-validation), версия {version}. "
            "[Receipt загрузки](../results/kaggle/download_receipt.json), "
            "[JUnit](../results/kaggle/task1_pytest.xml), "
            "[лог](../results/kaggle/llm-int4-project-task1-validation.log). "
            "SHA256 исходников и архива совпали с локальным кодом. Использовано одно устройство `cuda:0`.", "",
            "Для каждой матрицы проверены точное совпадение packed bytes и FP16-масштабов с PyTorch, знаки, диапазон INT4, нулевой padding, конечность восстановления и ошибка не более 0,50001 масштаба.", "",
            "| Случай | Форма W | Ошибки байтов / масштабов | MAE | RMSE | Max abs error | Packed / total compression |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for case in result["cases"]:
            if case["name"].startswith("llama_"):
                text.append(
                    f"| {case['name']} | {case['shape']} | {case['packed_byte_mismatches']} / {case['scale_mismatches']} | "
                    f"{case['mae']:.7g} | {case['rmse']:.7g} | {case['max_absolute_error']:.7g} | "
                    f"{case['packed_compression']:.4f}× / {case['total_compression']:.4f}× |"
                )
        text.append("")
    return "\n".join(text) + "\n"


def main():
    cpu_path = ROOT / "results/task1_cpu_validation.json"
    gpu_path = ROOT / "results/kaggle/task1_gpu_validation.json"
    cpu, gpu = read_json(cpu_path), read_json(gpu_path)
    sections = [
        "# Задание 1. FP16 → INT4 и упаковка в INT8\n",
        "## Объём работы\n\nРеализован собственный Triton-кернель и эталон на PyTorch. Кернель принимает FP16-матрицу `[N, K]` с конечными значениями и возвращает упакованные веса (по два в байте) и масштабы групп в FP16. Этапы 2-5, инференс модели и perplexity в эту работу не входят.\n",
        "## Алгоритм и интерфейс\n\nПо умолчанию в группе 128 весов одной строки. `amax` и деление вычисляются в FP32. Масштаб `max(amax / 7, 2**-24)` округляется в FP16; для нулевой группы масштаб равен 1. Затем `q = clamp(round_even(w_fp32 / scale_saved_fp32), -7, 7)`. В Triton используются `tl.div_rn` и `libdevice.nearbyint`.\n\nЧётный вес хранится в младшей тетраде, а нечётный занимает старшую: `(q_even & 15) | ((q_odd & 15) << 4)`. В INT8 хранятся биты двух весов. При распаковке знак каждого веса восстанавливается отдельно. Последний отсутствующий вес при нечётной ширине равен нулю.\n\n`PackedInt4(packed, scales, shape, group_size)` не удерживает исходные FP16-веса. Одна Triton-программа обрабатывает до восьми групп строки. Strides входа учитываются, поэтому копия неконтинуальной матрицы не требуется.\n",
        "## Память\n\nГруппа из 128 весов занимает 256 байт в FP16. После упаковки остаются 64 байта весов и 2 байта масштаба. Это даёт сжатие **4×** для весов и **3,8788×** с учётом масштаба. Для нечётной ширины и неполных групп учитывается padding. Проверяется реальный размер tensor storage. Память CUDA allocator, исходная матрица и временные буферы не выдаются за размер сохранённого представления.\n",
        result_section("Локальные CPU-проверки", cpu, cpu_path, ROOT / "results/task1_cpu_pytest.xml"),
        result_section("GPU-проверки Kaggle", gpu, gpu_path, ROOT / "results/kaggle/task1_pytest.xml"),
        "## Воспроизведение\n\n```bash\npython -m pytest tests/test_reference.py tests/test_gpu.py -q\npython scripts/run_task1.py --device cuda --large --output results/task1_gpu_validation.json\n```\n\nДля Kaggle: `python scripts/build_kaggle.py`; затем запуск папки `kaggle/task1` и скачивание результатов в `results/kaggle`. Подробные команды и настройки окружения находятся в [README](../README.md). Архив исходников проверяется по SHA256 перед исполнением.\n",
        "## Ограничения\n\n- Использованы синтетические матрицы, включая формы всех Linear Llama. Реальные веса Llama и WikiText-2 для задания 1 не требуются.\n- Граница ошибки квантизации проверяется отдельно от точного совпадения кернеля с эталоном.\n- Ускорение matmul, качество модели и четырёхкратное уменьшение всей VRAM не заявляются.\n- Для T4 подготовлен совместимый стек PyTorch 2.5.1 / Triton 3.1.0; фактическое GPU-окружение приводится только из артефакта запуска. Для следующих этапов с BF16 выбрана L4.\n",
        "## Источники\n\n- [Triton precise division](https://triton-lang.org/main/python-api/generated/triton.language.div_rn.html).\n- [Triton libdevice](https://triton-lang.org/main/getting-started/tutorials/07-extern-functions.html).\n- [PyTorch round](https://docs.pytorch.org/docs/stable/generated/torch.round.html).\n- [Конфигурация Llama](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/blob/main/config.json).\n",
    ]
    output = ROOT / "reports/TASK1_REPORT.md"
    output.parent.mkdir(exist_ok=True)
    output.write_text("\n".join(sections).rstrip() + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
