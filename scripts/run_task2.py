"""Task 2 correctness, quantization-error and workspace validation."""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_int4 import dequantize_reference, matmul, quantize, quantize_reference
from llm_int4.matmul import matmul_backend
from run_task1 import LLAMA_SHAPES, environment


def source_manifest():
    paths = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    paths += [ROOT / "scripts/run_task1.py", ROOT / "scripts/run_task2.py", ROOT / "pyproject.toml"]
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return {"sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), "files": files}


@torch.no_grad()
def check(name, x, w, q, backend):
    cuda = x.device.type == "cuda"
    if cuda:
        warmup = matmul(x, q)
        torch.cuda.synchronize()
        del warmup
        before = torch.cuda.memory_allocated()
        requested_before = torch.cuda.memory_stats()['requested_bytes.all.current']
        torch.cuda.reset_peak_memory_stats()
        actual = matmul(x, q)
        torch.cuda.synchronize()
        extra = torch.cuda.max_memory_allocated() - before
        requested_extra = torch.cuda.memory_stats()['requested_bytes.all.peak'] - requested_before
        # Allocator blocks may be larger than requested tensors (unsplit cache
        # blocks). Check requested bytes; retain allocated bytes as diagnostics.
        output_bytes = actual.numel() * actual.element_size()
        assert requested_extra <= output_bytes + 4096, (
            f'workspace requested: {requested_extra}, output: {output_bytes}, allocated: {extra}'
        )
    else:
        actual = None
        extra = None
        requested_extra = None
    # BF16 rounding of reconstructed weights is part of the matmul contract.
    restored_fp32 = dequantize_reference(q, dtype=torch.bfloat16).float()
    original_fp32 = w.bfloat16().float()
    totals = dict(kernel_abs=0., kernel_squared=0., reference_squared=0.,
                  quant_squared=0., original_squared=0.)
    max_error = 0.
    for start in range(0, x.shape[0], 64):
        xx = x[start:start + 64].float()
        reference = (xx @ restored_fp32.T).bfloat16().float()
        baseline = (xx @ original_fp32.T).bfloat16().float()
        got = actual[start:start + 64].float() if cuda else reference
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, reference, atol=.002, rtol=.01)
        error = got - reference
        max_error = max(max_error, float(error.abs().max()))
        totals['kernel_abs'] += float(error.abs().sum())
        totals['kernel_squared'] += float(error.square().sum())
        totals['reference_squared'] += float(reference.square().sum())
        totals['quant_squared'] += float((reference - baseline).square().sum())
        totals['original_squared'] += float(baseline.square().sum())
    count = x.shape[0] * w.shape[0]
    return {
        'name': name, 'x_shape': list(x.shape), 'w_shape': list(w.shape),
        'x_stride': list(x.stride()), 'group_size': q.group_size,
        'backend': backend if cuda else 'pytorch_reference_only',
        'triton_executed': cuda, 'output_dtype': 'bfloat16',
        'kernel_max_abs_error': max_error,
        'kernel_mae': totals['kernel_abs'] / count,
        'kernel_rmse': (totals['kernel_squared'] / count)**.5,
        'kernel_relative_frobenius_error': (totals['kernel_squared'] / max(totals['reference_squared'], 1e-30))**.5,
        'quantization_relative_frobenius_error': (totals['quant_squared'] / max(totals['original_squared'], 1e-30))**.5,
        'output_bytes': count * 2, 'kernel_peak_extra_allocated_bytes': extra,
        'kernel_peak_extra_requested_bytes': requested_extra,
        'passed': True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--seed', type=int, default=20261121)
    parser.add_argument('--output', type=Path, default=Path('results/task2_validation.json'))
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was required; refusing CPU fallback')
    device = torch.device(args.device)
    selected = matmul_backend(device) if device.type == 'cuda' else 'pytorch_reference_only'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(args.seed)
    report = {
        'schema_version': 1, 'created_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'seed': args.seed, 'environment': environment(device), 'source': source_manifest(),
        'backend': selected, 'native_bf16_tensorcore_executed': selected == 'tensorcore',
        'contract': 'BF16 X @ BF16(dequantize(INT4 W)).T, FP32 accumulator, BF16 output',
        'scope': 'task 2 correctness; synthetic weights; no speedup benchmark or model inference',
        'tolerance': {'atol': .002, 'rtol': .01}, 'tf32_enabled': False,
        'cases': [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        small = [(1, 1, 1, 128), (1, 17, 129, 128), (3, 7, 33, 128),
                 (17, 65, 127, 128), (33, 63, 128, 128), (65, 67, 257, 128),
                 (5, 13, 1153, 128), (4, 9, 67, 2), (4, 9, 513, 256), (4, 9, 1153, 1024)]
        shapes = [('small_' + str(i), n, k, [m], g) for i, (m, n, k, g) in enumerate(small)]
        if args.large:
            shapes += [('llama_' + name, n, k, [1, 128, 512, 2048], 128) for name, (n, k) in LLAMA_SHAPES]
        for name, n, k, rows, group_size in shapes:
            w = (torch.randn((n, k), device=device) * .02).half()
            q = quantize(w, group_size) if device.type == 'cuda' else quantize_reference(w, group_size)
            for m in rows:
                x = torch.randn((m, k), device=device).bfloat16()
                record = check(name + '_m' + str(m), x, w, q, selected)
                report['cases'].append(record)
                print(f"PASS {record['name']} X={list(x.shape)} W={list(w.shape)} backend={selected} max_abs={record['kernel_max_abs_error']:.7g}", flush=True)
                del x
            del w, q
        report['passed'] = True
    except Exception as exc:
        report.update(passed=False, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['case_count'] = len(report['cases'])
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print('Report:', args.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
