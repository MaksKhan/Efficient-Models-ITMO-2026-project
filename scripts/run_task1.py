"""Reproducible validation of task 1; no LLM or dataset download is needed."""

import argparse
import datetime as dt
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_int4 import dequantize_reference, quantize, quantize_reference
from llm_int4.experiments import source_manifest

LLAMA_SHAPES = [
    ("q_o_proj", (2048, 2048)),
    ("k_v_proj", (512, 2048)),
    ("gate_up_proj", (8192, 2048)),
    ("down_proj", (2048, 8192)),
    ("lm_head", (128256, 2048)),
]


def environment(device):
    result = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        result["triton"] = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        result["triton"] = None
    if device.type == "cuda":
        result.update({
            "gpu": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "device_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
            "visible_gpu_count": torch.cuda.device_count(),
        })
    return result


def cases(device, seed, include_large):
    rng = torch.Generator(device=device).manual_seed(seed)

    def normal(shape, scale=1.0):
        return (torch.randn(shape, generator=rng, device=device) * scale).half()

    yield "zeros", torch.zeros((3, 129), dtype=torch.float16, device=device)
    yield "positive_constant", torch.full((3, 256), 2.0, dtype=torch.float16, device=device)
    yield "negative_constant", torch.full((3, 256), -2.0, dtype=torch.float16, device=device)
    yield "rounding_ties", torch.tensor(
        [[7, -7, .5, -.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5]],
        dtype=torch.float16, device=device,
    )
    yield "tiny_subnormals", torch.tensor(
        [[0, 2**-24, -(2**-24), 2**-23, -(2**-23)]],
        dtype=torch.float16, device=device,
    )
    yield "fp16_limits", torch.tensor(
        [[65504, -65504, 32752, -32752, 0]], dtype=torch.float16, device=device,
    )
    for shape in [(1, 1), (3, 127), (3, 128), (3, 129), (7, 257), (2, 1153)]:
        yield f"normal_{shape[0]}x{shape[1]}", normal(shape)
    yield "normal_small_scale", normal((11, 513), 0.001)
    yield "normal_large_scale", normal((11, 513), 1000)
    yield "uniform", (torch.rand((5, 513), generator=rng, device=device) * 8 - 4).half()
    outlier = normal((3, 257), 0.01)
    outlier[0, 0] = 60000
    outlier[1, 128] = -60000
    yield "group_outliers", outlier
    yield "noncontiguous_transpose", normal((257, 7)).T
    yield "noncontiguous_columns", normal((7, 514))[:, ::2]
    if include_large:
        for name, shape in LLAMA_SHAPES:
            yield f"llama_{name}", normal(shape, 0.02)


@torch.no_grad()
def check_case(name, w, device):
    expected = quantize_reference(w)
    actual = quantize(w) if device.type == "cuda" else expected
    scale_mismatches = int(torch.count_nonzero(actual.scales != expected.scales))
    byte_mismatches = int(torch.count_nonzero(actual.packed != expected.packed))
    if scale_mismatches or byte_mismatches:
        raise ValueError(
            f"{name}: {scale_mismatches} scales and {byte_mismatches} bytes differ from reference"
        )
    restored = dequantize_reference(actual)
    diff = restored - w.float()
    scales = actual.scales.float().repeat_interleave(actual.group_size, dim=1)[:, :w.shape[1]]
    normalized = diff.abs() / scales
    max_scaled_error = float(normalized.max())
    if not (0 <= max_scaled_error <= 0.50001):
        raise ValueError(f"{name}: reconstruction error is {max_scaled_error} scale units")
    record = {
        "name": name,
        "shape": list(w.shape),
        "input_stride": list(w.stride()),
        "packed_shape": list(actual.packed.shape),
        "scale_shape": list(actual.scales.shape),
        "triton_executed": device.type == "cuda",
        "scale_mismatches": scale_mismatches,
        "packed_byte_mismatches": byte_mismatches,
        "mae": float(diff.abs().mean()),
        "rmse": float(diff.square().mean().sqrt()),
        "max_absolute_error": float(diff.abs().max()),
        "max_error_in_scale_units": max_scaled_error,
        **actual.storage_bytes(),
        "passed": True,
    }
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--large", action="store_true", help="include all five Llama weight shapes")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--output", type=Path, default=Path("results/task1_validation.json"))
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was required but is unavailable; refusing a CPU fallback")
    device = torch.device(args.device)
    report = {
        "schema_version": 1,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": args.seed,
        "group_size": 128,
        "quantized_range": [-7, 7],
        "rounding": "nearest_ties_to_even",
        "scale_dtype": "float16",
        "source": source_manifest(ROOT, scripts=("run_task1.py",)),
        "environment": environment(device),
        "scope": "synthetic FP16 matrices; no model inference or task-2 matmul",
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for name, w in cases(device, args.seed, args.large):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            record = check_case(name, w, device)
            report["cases"].append(record)
            print(f"PASS {name} {tuple(w.shape)} max_error/scale={record['max_error_in_scale_units']:.6f}", flush=True)
            del w
        report["passed"] = True
    except Exception as exc:
        report["passed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["case_count"] = len(report["cases"])
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Report: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
