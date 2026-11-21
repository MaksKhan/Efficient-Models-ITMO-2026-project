"""CPU oracle tests for module plumbing, tied weights and checkpoint restoration.

These inject the reference matmul explicitly. Production QuantLinear still
requires the Triton CUDA kernel; CPU tests do not introduce a runtime fallback.
"""

import pytest
import torch
from torch import nn

import llm_int4.linear as linear
from llm_int4 import matmul_reference, quantize_reference


@pytest.fixture
def reference_backend(monkeypatch):
    monkeypatch.setattr(
        linear, "matmul", lambda x, q, config=None: matmul_reference(x, q)
    )


@pytest.mark.parametrize("shape", [(32,), (7, 32), (2, 7, 32)])
@pytest.mark.parametrize("bias", [False, True])
def test_leading_dimensions_and_bias(reference_backend, shape, bias):
    dense = nn.Linear(32, 17, bias=bias, dtype=torch.bfloat16)
    quant = linear.QuantLinear.from_linear(dense, quantizer=quantize_reference)
    x = torch.randn(shape, dtype=torch.bfloat16)
    result = quant(x)
    assert result.shape == (*shape[:-1], 17)
    assert result.dtype == torch.bfloat16
    assert quant.scales.dtype == torch.float16
    assert not list(quant.parameters())
    state = dict(quant.named_buffers())
    assert {"packed", "scales"} <= state.keys()


def tiny_model():
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=True,
        attention_bias=True,
        mlp_bias=True,
    )
    return transformers.AutoModelForCausalLM.from_config(
        config, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()


@torch.inference_mode()
def test_tied_embedding_replacement_and_roundtrip(reference_backend, tmp_path):
    model = tiny_model()
    embedding = model.model.embed_tokens.weight
    assert model.lm_head.weight.data_ptr() == embedding.data_ptr()
    before = linear.model_storage(model)
    rows = linear.replace_linears(model, quantizer=quantize_reference)
    assert len(rows) == 15  # 2 blocks x 7 linears + lm_head.
    assert model.model.embed_tokens.weight is embedding
    assert not model.config.tie_word_embeddings
    assert not any(isinstance(m, nn.Linear) for m in model.modules())
    assert linear.model_storage(model)["by_dtype"]["torch.int8"] > 0
    assert (
        before["unique_storage_bytes"]
        > linear.model_storage(model)["unique_storage_bytes"]
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    model.generation_config.max_new_tokens = 19
    expected = model(ids, use_cache=False).logits
    linear.save_quantized(model, tmp_path, rows, original_tied_embeddings=True)
    restored = linear.load_quantized(tmp_path, device="cpu")
    assert torch.equal(expected, restored(ids, use_cache=False).logits)
    assert linear.model_storage(model) == linear.model_storage(restored)
    assert restored.generation_config.max_new_tokens == 19
    assert restored.model.layers[0].self_attn.q_proj.scales.dtype == torch.float16


@torch.inference_mode()
def test_chunked_head_matches_dense_causal_loss():
    from llm_int4.evaluation import perplexity

    model = tiny_model()
    ids = torch.tensor([[1, 7, 3, 11, 4, 5, 2]])
    logits = model(ids, use_cache=False).logits
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].float().reshape(-1, 128), ids[:, 1:].reshape(-1)
    )
    result = perplexity(model, ids, window=16, stride=8, head_chunk=2)
    assert result["perplexity"] == pytest.approx(float(loss.exp()), rel=1e-6)
