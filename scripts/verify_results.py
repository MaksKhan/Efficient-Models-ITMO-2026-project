"""Verify saved experiment results against the sources archived with each run."""

import argparse
import ast
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def junit(path, total, skipped):
    suite = ET.parse(ROOT / path).getroot().find("testsuite")
    assert int(suite.attrib["tests"]) == total
    assert int(suite.attrib["skipped"]) == skipped
    assert int(suite.attrib["failures"]) == int(suite.attrib["errors"]) == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-working-tree", action="store_true",
        help="also require local source files to match the final GPU run",
    )
    args = parser.parse_args()
    benchmark = read("results/kaggle_task3/task3_benchmark.json")
    final = read("results/kaggle_task45/results/task5_evaluation.json")
    integration = read("results/kaggle_task45/results/task4_integration.json")
    smoke = read("results/kaggle_smoke/results/task5_evaluation.json")
    assert (
        benchmark["passed"]
        and final["passed"]
        and integration["passed"]
        and smoke["passed"]
    )
    assert final["mode"] == "evaluate" and smoke["mode"] == "smoke"
    assert len(benchmark["cases"]) == 15
    expected = {
        (m, n, k)
        for m in (128, 512, 2048)
        for n, k in (
            (2048, 2048),
            (512, 2048),
            (8192, 2048),
            (2048, 8192),
            (128256, 2048),
        )
    }
    assert {(x["m"], x["n"], x["k"]) for x in benchmark["cases"]} == expected
    for row in benchmark["cases"]:
        actual = (
            row["baseline"]["cuda_ms"]["median"] / row["quantized"]["cuda_ms"]["median"]
        )
        assert math.isclose(row["speedup"], actual)
        assert len(row["candidates"]) == 6
    assert integration["replaced_count"] == len(integration["replaced"]) == 113
    assert integration["checkpoint_roundtrip_bit_exact"]
    assert integration["generation_roundtrip_bit_exact"]
    assert integration["original_tied_embeddings"]
    assert read("results/kaggle_task45/run_status.json")["status"] == "COMPLETE"
    receipt = read("results/kaggle_task45/checkpoint_receipt.json")
    assert len(receipt["files"]) == len(integration["checkpoint_files"]) == 8
    for item in receipt["files"]:
        assert (
            item["bytes"]
            == integration["checkpoint_files"][Path(item["file"]).name]["bytes"]
        )
    for key in ("baseline", "quantized"):
        ppl = final[key]["ppl"]
        rows = ppl["windows"]
        assert ppl["passed"] and len(rows) == 282
        assert ppl["corpus_tokens"] == 289077
        assert sum(x["targets"] for x in rows) == ppl["predicted_tokens"] == 289076
        previous_target_end = 1
        for row in rows:
            assert row["first_target"] == previous_target_end
            assert row["end"] - row["first_target"] == row["targets"]
            assert row["end"] - row["begin"] <= 2048
            previous_target_end = row["end"]
        assert previous_target_end == 289077
        assert math.isclose(
            math.exp(ppl["total_nll"] / ppl["predicted_tokens"]), ppl["perplexity"]
        )
        assert math.isclose(sum(x["nll"] for x in rows), ppl["total_nll"])
        separate = read(f"results/kaggle_task45/results/{key}_ppl.json")
        assert separate == ppl
        generation = final[key]["speed"]["generation"]
        assert len(generation["token_ids"]) == generation["prompt_tokens"] + 32
        assert generation["new_tokens"] == 32 and generation["use_cache"]
    assert final["baseline"]["storage"]["unique_storage_bytes"] == 2471628800
    assert final["quantized"]["storage"]["unique_storage_bytes"] == 1162653696
    junit("results/kaggle_task3/pytest.xml", 57, 0)
    junit("results/kaggle_smoke/pytest.xml", 76, 0)
    junit("results/kaggle_task45/pytest.xml", 76, 0)
    junit("results/cpu_tasks345.xml", 76, 24)

    if args.check_working_tree:
        for path, digest in final["source"]["files"].items():
            assert sha(ROOT / path) == digest, f"changed after GPU run: {path}"
    for name in ("quantize.py", "kernels.py", "matmul.py", "matmul_kernel.py"):
        path = f"src/llm_int4/{name}"
        digest = final["source"]["files"][path]
        assert benchmark["source"]["files"][path] == digest
        assert sha(ROOT / path) == digest, f"kernel changed after GPU run: {path}"
    assert (
        sha(ROOT / "results/kaggle_task3/task3_benchmark.json")
        == final["benchmark_sha256"]
    )

    for stage, folder, report in [
        ("benchmark", "kaggle_task3", benchmark),
        ("smoke", "kaggle_smoke", smoke),
        ("evaluate", "kaggle_task45", final),
    ]:
        constants = {}
        for node in ast.parse((ROOT / f"kaggle/{stage}/run.py").read_text()).body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = node.value.value
        raw = base64.b64decode(constants["ARCHIVE_BASE64"])
        assert hashlib.sha256(raw).hexdigest() == constants["ARCHIVE_SHA256"]
        assert (
            read(f"results/{folder}/bundle.json")["sha256"]
            == constants["ARCHIVE_SHA256"]
        )
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for path, digest in report["source"]["files"].items():
                assert hashlib.sha256(archive.read(path)).hexdigest() == digest
    print("Verified archived sources, JUnit results, checkpoint metadata and measurements.")


if __name__ == "__main__":
    main()
