"""Benchmark W4A16 and BF16 matmul on Llama projection shapes."""

import argparse
from dataclasses import asdict
import datetime as dt
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_int4 import quantize, matmul, dequantize_reference
from llm_int4.matmul import MatmulConfig
from llm_int4.experiments import source_manifest, write_json, cuda_timing
from run_task1 import LLAMA_SHAPES, environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        parser.error(
            "BF16 matmul requires an NVIDIA GPU with compute capability 8.0 or later"
        )
    torch.manual_seed(20261121)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    report = dict(
        environment=environment(torch.device("cuda")),
        source=source_manifest(ROOT),
        created_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        seed=20261121,
        baseline="PyTorch BF16 X @ W.T; FP32 accumulation",
        cases=[],
        passed=False,
    )
    candidates = [
        MatmulConfig(32, 64, 64, 4, 2, False),
        MatmulConfig(32, 64, 64),
        MatmulConfig(32, 128, 64, 4, 3),
        MatmulConfig(64, 64, 64, 4, 3),
        MatmulConfig(64, 128, 64, 4, 3),
        MatmulConfig(64, 128, 128, 8, 3),
    ]
    try:
        for name, (n, k) in LLAMA_SHAPES:
            w = (torch.randn((n, k), device="cuda") * 0.02).half()
            torch.cuda.synchronize()
            start = time.perf_counter()
            q = quantize(w)
            torch.cuda.synchronize()
            quant_ms = (time.perf_counter() - start) * 1000
            w16 = w.bfloat16()
            del w
            reconstructed = dequantize_reference(q, dtype=torch.bfloat16)
            for m in [128, 512, 2048]:
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                ref = x @ reconstructed.T
                timings = []
                for config in candidates:
                    actual = matmul(x, q, config=config)
                    torch.testing.assert_close(actual, ref, atol=0.002, rtol=0.01)
                    del actual
                    timing = cuda_timing(
                        lambda: matmul(x, q, config=config), repeats=10
                    )
                    timings.append(dict(config=asdict(config), timing=timing))
                best = min(timings, key=lambda r: r["timing"]["cuda_ms"]["median"])[
                    "config"
                ]
                chosen = MatmulConfig(**best)
                # Measure the winner again on fresh samples.
                quant_t = cuda_timing(
                    lambda: matmul(x, q, config=chosen), repeats=args.repeats
                )
                baseline_t = cuda_timing(lambda: x @ w16.T, repeats=args.repeats)
                actual = matmul(x, q, config=chosen)
                baseline = x @ w16.T
                err = actual.float() - ref.float()
                qerr = ref.float() - baseline.float()
                row = dict(
                    name=name,
                    m=m,
                    n=n,
                    k=k,
                    selected_config=best,
                    candidates=timings,
                    quantized=quant_t,
                    baseline=baseline_t,
                    speedup=baseline_t["cuda_ms"]["median"]
                    / quant_t["cuda_ms"]["median"],
                    kernel_max_abs=float(err.abs().max()),
                    kernel_relative_frobenius=float(err.norm() / ref.float().norm()),
                    quantization_relative_frobenius=float(
                        qerr.norm() / baseline.float().norm()
                    ),
                    quantization_first_call_ms=quant_ms,
                    **q.storage_bytes(),
                )
                report["cases"].append(row)
                write_json(args.output, report)
                print(
                    "BENCH",
                    name,
                    m,
                    "speedup",
                    round(row["speedup"], 3),
                    "config",
                    best,
                    flush=True,
                )
                del x, ref, actual, baseline, err, qerr
            del q, w16, reconstructed
        report["passed"] = True
    finally:
        write_json(args.output, report)


if __name__ == "__main__":
    main()
