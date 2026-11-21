"""Real Llama integration, checkpoint roundtrip, speed and WikiText-2 PPL.

Run smoke first. The evaluate mode changes corpus length and timing repetitions,
not the model or evaluation protocol. All assets must already be local: offline
GPU jobs never download weights or install packages from the network.
"""

import argparse
import datetime as dt
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_int4 import dequantize_reference
from llm_int4.evaluation import perplexity
from llm_int4.experiments import cuda_timing, source_manifest, write_json
from llm_int4.format import PackedInt4
from llm_int4.linear import (
    QuantLinear,
    load_quantized,
    model_storage,
    replace_linears,
    save_quantized,
)
from run_task1 import environment


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def errors(actual, reference):
    a, b = actual.float(), reference.float()
    diff = a - b
    return dict(
        max_abs=float(diff.abs().max()),
        relative_frobenius=float(diff.norm() / b.norm().clamp_min(1e-30)),
    )


def load_dense(assets):
    # No device_map/accelerate dependency. There is enough CPU memory for the
    # 1B BF16 checkpoint; only the completed model is transferred to one L4.
    return (
        AutoModelForCausalLM.from_pretrained(
            assets / "model",
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )


@torch.inference_mode()
def probe(model, ids):
    """Capture one whole decoder block and final logits on identical input."""
    capture = {}

    def hook(module, args, output):
        tensor = output[0] if isinstance(output, tuple) else output
        capture["first_block"] = tensor.detach().cpu()

    handle = model.model.layers[0].register_forward_hook(hook)
    try:
        logits = model(input_ids=ids, use_cache=False).logits
        # A small slice is sufficient for bit-exact checkpoint verification.
        capture["last_logits"] = logits[:, -8:, :].detach().cpu()
        capture["finite"] = bool(torch.isfinite(logits).all())
    finally:
        handle.remove()
    return capture


@torch.inference_mode()
def speed(model, tokens, prompt, tokenizer, *, smoke):
    """Full forward includes lm_head for every position; generation includes prefill.

    Every output is consumed/synchronized inside cuda_timing. Model loading,
    quantization, tokenization and compilation are outside the measured region.
    Fixed generation length prevents EOS differences from changing the workload.
    """
    forward = []
    for length in (128, 512, 2048):
        ids = tokens[:, :length].to("cuda")
        fn = lambda: model(input_ids=ids, use_cache=False, logits_to_keep=0).logits
        timing = cuda_timing(fn, warmup=3, repeats=3 if smoke else 20)
        torch.cuda.synchronize()
        stats = torch.cuda.memory_stats()
        requested_before = stats["requested_bytes.all.current"]
        torch.cuda.reset_peak_memory_stats()
        out = fn()
        torch.cuda.synchronize()
        stats = torch.cuda.memory_stats()
        timing.update(
            m=length,
            batch_size=1,
            output_shape=list(out.shape),
            tokens_per_second=length / (timing["wall_ms"]["median"] / 1000),
            requested_bytes_before=requested_before,
            peak_requested_bytes=stats["requested_bytes.all.peak"],
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        forward.append(timing)
        print("FORWARD", length, timing["wall_ms"]["median"], "ms", flush=True)
        del out, ids
    generation_kwargs = dict(
        input_ids=prompt,
        max_new_tokens=32,
        min_new_tokens=32,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=model.config.eos_token_id,
    )
    generate = lambda: model.generate(**generation_kwargs)
    generated = generate()
    assert generated.shape[1] - prompt.shape[1] == 32
    timing = cuda_timing(generate, warmup=1, repeats=2 if smoke else 5)
    timing.update(
        prompt_tokens=prompt.numel(),
        new_tokens=32,
        batch_size=1,
        use_cache=True,
        do_sample=False,
        tokens_per_second=32 / (timing["wall_ms"]["median"] / 1000),
        token_ids=generated[0].tolist(),
        text=tokenizer.decode(generated[0], skip_special_tokens=False),
    )
    return dict(forward=forward, generation=timing)


def score(model, tokens, path):
    """Write a recoverable text/JSON progress record every ten windows."""
    progress_rows = []

    def update(row):
        progress_rows.append(row)
        if row["window"] % 10 == 0:
            write_json(path, dict(passed=False, windows=progress_rows))
            print(
                "PPL",
                path.stem,
                "window",
                row["window"],
                "tokens",
                row["cumulative_tokens"],
                "ppl",
                round(row["cumulative_ppl"], 5),
                flush=True,
            )

    result = perplexity(model, tokens, progress=update)
    result["passed"] = True
    write_json(path, result)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "evaluate"], required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    torch.manual_seed(20261121)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    manifest = json.loads((args.assets / "asset_manifest.json").read_text())
    # Hash inputs before using them; matching filenames alone do not establish
    # that two runs scored the same model revision, corpus or token sequence.
    for name, info in manifest["files"].items():
        if name.startswith("model/") or name.startswith("wikitext2_"):
            assert digest(args.assets / name) == info["sha256"], name
    tokens = torch.load(args.assets / "wikitext2_test_tokens.pt", weights_only=True)
    assert tokens.shape == (1, manifest["token_count"])
    if smoke:
        tokens = tokens[:, :4096]
    tokenizer = AutoTokenizer.from_pretrained(
        args.assets / "model", local_files_only=True
    )
    # This text is only a deterministic throughput/integration example. PPL
    # uses the unformatted corpus, never this prompt or a chat template.
    prompt_text = "The capital of France is"
    prompt = tokenizer(prompt_text, return_tensors="pt")["input_ids"].to("cuda")
    tuning_path = next(Path("/kaggle/input").rglob("task3_benchmark.json"))
    tuning = json.loads(tuning_path.read_text())
    assert tuning["passed"] and len(tuning["cases"]) == 15
    report = dict(
        mode=args.mode,
        passed=False,
        environment=environment(torch.device("cuda")),
        transformers=importlib.metadata.version("transformers"),
        source=source_manifest(ROOT),
        assets=manifest,
        benchmark_sha256=digest(tuning_path),
        seed=20261121,
        created_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        generation_prompt=prompt_text,
        corpus_tokens=tokens.numel(),
        attention_backend="sdpa",
        all_linear_including_lm_head=True,
    )
    integration = dict(passed=False)
    write_json(out / "task5_evaluation.json", report)

    print("LOAD_BASELINE", flush=True)
    model = load_dense(args.assets)
    assert sum(isinstance(m, torch.nn.Linear) for m in model.modules()) == 113
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    assert tied
    baseline_storage = model_storage(model)
    baseline_probe = probe(model, tokens[:, :128].to("cuda"))
    baseline_speed = speed(model, tokens, prompt, tokenizer, smoke=smoke)
    baseline_ppl = score(model, tokens, out / "baseline_ppl.json")
    report["baseline"] = dict(
        storage=baseline_storage, speed=baseline_speed, ppl=baseline_ppl
    )
    write_json(out / "task5_evaluation.json", report)
    # Sequential models prevent one method's weights occupying GPU memory while
    # timing the other. Reload the exact checkpoint for the quantization pass.
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("QUANTIZE_ALL_LINEAR", flush=True)
    model = load_dense(args.assets)
    torch.cuda.synchronize()
    started = time.perf_counter()
    replaced = replace_linears(model, tuning=tuning)
    torch.cuda.synchronize()
    conversion_seconds = time.perf_counter() - started
    assert len(replaced) == 113
    assert sum(isinstance(m, QuantLinear) for m in model.modules()) == 113
    assert not any(isinstance(m, torch.nn.Linear) for m in model.modules())
    assert model.model.embed_tokens.weight.dtype == torch.bfloat16
    quant_storage = model_storage(model)
    quant_probe = probe(model, tokens[:, :128].to("cuda"))
    assert quant_probe["finite"] and baseline_probe["finite"]
    # A real q_proj layer is compared to the same rounded dequantized weights.
    # This isolates kernel/integration error from the intended quantization loss.
    layer = model.model.layers[0].self_attn.q_proj
    x = torch.randn((1, 128, layer.in_features), device="cuda", dtype=torch.bfloat16)
    q = PackedInt4(
        layer.packed,
        layer.scales,
        (layer.out_features, layer.in_features),
        layer.group_size,
    )
    reference = x @ dequantize_reference(q, dtype=torch.bfloat16).T
    actual = layer(x)
    torch.testing.assert_close(actual, reference, atol=0.002, rtol=0.01)
    layer_error = errors(actual, reference)
    del layer, q, x, reference, actual
    integration.update(
        original_tied_embeddings=tied,
        replaced_count=len(replaced),
        replaced=replaced,
        conversion_seconds=conversion_seconds,
        original_storage=baseline_storage,
        quantized_storage=quant_storage,
        storage_reduction=baseline_storage["unique_storage_bytes"]
        / quant_storage["unique_storage_bytes"],
        real_q_proj_error=layer_error,
        first_block_error=errors(
            quant_probe["first_block"], baseline_probe["first_block"]
        ),
        final_logits_error=errors(
            quant_probe["last_logits"], baseline_probe["last_logits"]
        ),
    )

    print("CHECKPOINT_ROUNDTRIP", flush=True)
    generation_before_save = model.generate(
        input_ids=prompt,
        max_new_tokens=32,
        min_new_tokens=32,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=model.config.eos_token_id,
    )[0].tolist()
    checkpoint = out.parent / "quantized_model"
    save_quantized(model, checkpoint, replaced, original_tied_embeddings=tied)
    tokenizer.save_pretrained(checkpoint)
    # Release the first instance before reconstruction; a loader cannot rely on
    # any in-memory Python attributes of the original QuantLinear modules.
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = load_quantized(checkpoint)
    restored = probe(model, tokens[:, :128].to("cuda"))
    assert torch.equal(restored["last_logits"], quant_probe["last_logits"])
    assert torch.equal(restored["first_block"], quant_probe["first_block"])
    assert model_storage(model) == quant_storage
    integration.update(
        checkpoint_roundtrip_bit_exact=True,
        checkpoint_files={
            p.name: dict(bytes=p.stat().st_size, sha256=digest(p))
            for p in checkpoint.iterdir()
            if p.is_file()
        },
    )
    quant_speed = speed(model, tokens, prompt, tokenizer, smoke=smoke)
    assert quant_speed["generation"]["token_ids"] == generation_before_save
    integration["generation_roundtrip_bit_exact"] = True
    integration["passed"] = True
    write_json(out / "task4_integration.json", integration)
    # Repeat generation after reloading a checkpoint in a fresh model instance.
    # probe already establishes full decoder/head restoration on 128 tokens.
    quant_ppl = score(model, tokens, out / "quantized_ppl.json")
    report["quantized"] = dict(storage=quant_storage, speed=quant_speed, ppl=quant_ppl)
    report["comparison"] = dict(
        ppl_absolute_change=quant_ppl["perplexity"] - baseline_ppl["perplexity"],
        ppl_relative_change=quant_ppl["perplexity"] / baseline_ppl["perplexity"] - 1,
        storage_reduction=integration["storage_reduction"],
        forward_speedup={
            str(b["m"]): b["wall_ms"]["median"] / q["wall_ms"]["median"]
            for b, q in zip(baseline_speed["forward"], quant_speed["forward"])
        },
        generation_speedup=quant_speed["generation"]["tokens_per_second"]
        / baseline_speed["generation"]["tokens_per_second"],
    )
    report["passed"] = True
    write_json(out / "task5_evaluation.json", report)
    if smoke:
        # Retain just the final evaluation checkpoint, not a second 1.16GB copy.
        shutil.rmtree(checkpoint)
    print("TASK45_COMPLETE", json.dumps(report["comparison"]), flush=True)


if __name__ == "__main__":
    main()
