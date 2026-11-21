"""Shared experiment bookkeeping and synchronized CUDA timing."""

import hashlib
import json
from pathlib import Path
import statistics
import time

import torch


def source_manifest(root):
    root = Path(root)
    paths = sorted((root / "src").rglob("*.py")) + sorted((root / "tests").glob("*.py"))
    paths += sorted(p for p in (root / "scripts").glob("run_*.py"))
    paths += [root / "pyproject.toml"]
    files = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }
    return {
        "sha256": hashlib.sha256(
            json.dumps(files, sort_keys=True).encode()
        ).hexdigest(),
        "files": files,
    }


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def cuda_timing(fn, *, warmup=5, repeats=30):
    """One result per iteration, CUDA events + synchronized wall time.

    Warmup excludes compilation and first-use library setup. Each sample waits
    for completion; both methods include output allocation and Python dispatch.
    Report the median and spread rather than the fastest observed sample.
    """
    for _ in range(warmup):
        out = fn()
        del out
    torch.cuda.synchronize()
    gpu_ms, wall_ms = [], []
    for _ in range(repeats):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start = time.perf_counter()
        begin.record()
        out = fn()
        end.record()
        end.synchronize()
        wall_ms.append((time.perf_counter() - start) * 1000)
        gpu_ms.append(begin.elapsed_time(end))
        del out

    def describe(values):
        ordered = sorted(values)
        return {
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
            "p20": ordered[int(0.2 * (len(ordered) - 1))],
            "p80": ordered[int(0.8 * (len(ordered) - 1))],
        }

    return {
        "cuda_ms": describe(gpu_ms),
        "wall_ms": describe(wall_ms),
        "repeats": repeats,
        "warmup": warmup,
    }
