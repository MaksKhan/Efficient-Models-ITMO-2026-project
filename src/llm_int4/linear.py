"""Quantized linear layers and checkpoint I/O."""

import json
from pathlib import Path

import torch
from torch import nn

from .format import PackedInt4
from .matmul import MatmulConfig, matmul
from .quantize import quantize


class QuantLinear(nn.Module):
    """Linear layer with BF16 activations and packed INT4 weights."""

    def __init__(
        self,
        in_features,
        out_features,
        group_size=128,
        bias=False,
        *,
        device="cpu",
        configs=None,
    ):
        super().__init__()
        self.in_features, self.out_features, self.group_size = (
            in_features,
            out_features,
            group_size,
        )
        self.configs = configs or {}
        self.register_buffer(
            "packed",
            torch.empty(
                (out_features, (in_features + 1) // 2), dtype=torch.int8, device=device
            ),
        )
        self.register_buffer(
            "scales",
            torch.empty(
                (out_features, (in_features + group_size - 1) // group_size),
                dtype=torch.float16,
                device=device,
            ),
        )
        self.register_buffer(
            "bias",
            (
                torch.empty(out_features, dtype=torch.bfloat16, device=device)
                if bias
                else None
            ),
        )

    @classmethod
    @torch.no_grad()
    def from_linear(cls, layer, group_size=128, *, quantizer=quantize, configs=None):
        fp16 = layer.weight.detach().to(torch.float16)
        if not torch.isfinite(fp16).all():
            raise ValueError("weight conversion to FP16 produced nonfinite values")
        q = quantizer(fp16, group_size)
        result = cls(
            layer.in_features,
            layer.out_features,
            group_size,
            layer.bias is not None,
            device=layer.weight.device,
            configs=configs,
        )
        result.packed, result.scales = q.packed, q.scales
        if layer.bias is not None:
            result.bias = layer.bias.detach().to(torch.bfloat16).clone()
        return result

    def forward(self, x):
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError("last activation dimension must equal in_features")
        leading = x.shape[:-1]
        flat = x.reshape(-1, self.in_features)
        config_data = self.configs.get(str(flat.shape[0]))
        config = MatmulConfig(**config_data) if config_data else None
        q = PackedInt4(
            self.packed,
            self.scales,
            (self.out_features, self.in_features),
            self.group_size,
        )
        out = matmul(flat, q, config=config)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*leading, self.out_features)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, group_size={self.group_size}, bias={self.bias is not None}"


def replace_linears(model, *, group_size=128, quantizer=quantize, tuning=None):
    """Quantize every Linear, including lm_head. Tied embeddings keep their BF16 table."""
    rows = (tuning or {}).get("cases", [])
    replaced = []
    for name, layer in list(model.named_modules()):
        if not isinstance(layer, nn.Linear):
            continue
        configs = {
            str(row["m"]): row["selected_config"]
            for row in rows
            if (row["n"], row["k"]) == (layer.out_features, layer.in_features)
        }
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        replacement = QuantLinear.from_linear(
            layer, group_size, quantizer=quantizer, configs=configs
        )
        setattr(parent, child, replacement)
        replaced.append(
            dict(
                name=name,
                in_features=layer.in_features,
                out_features=layer.out_features,
                group_size=group_size,
                bias=layer.bias is not None,
                configs=configs,
            )
        )
    if hasattr(model, "config"):
        model.config.tie_word_embeddings = False
    return replaced


def model_storage(model):
    """Count distinct storages in state_dict, including persistent buffers."""
    seen = set()
    total = 0
    by_dtype = {}
    for tensor in model.state_dict().values():
        if not isinstance(tensor, torch.Tensor):
            continue
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
        if key in seen:
            continue
        seen.add(key)
        size = storage.nbytes()
        total += size
        by_dtype[str(tensor.dtype)] = by_dtype.get(str(tensor.dtype), 0) + size
    return dict(
        unique_storage_bytes=total, by_dtype=by_dtype, unique_storages=len(seen)
    )


def save_quantized(model, folder, replaced, *, original_tied_embeddings):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(folder)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(folder)
    metadata = dict(
        format_version=1,
        group_sizes=sorted({row["group_size"] for row in replaced}),
        packing="even_low_odd_high_signed_int4",
        scale_dtype="float16",
        activation_dtype="bfloat16",
        output_dtype="bfloat16",
        original_tied_embeddings=original_tied_embeddings,
        linears=replaced,
    )
    (folder / "quantization.json").write_text(json.dumps(metadata, indent=2) + "\n")
    torch.save(
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        folder / "quantized_state.pt",
    )


def load_quantized(folder, *, device="cuda"):
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

    folder = Path(folder)
    metadata = json.loads((folder / "quantization.json").read_text())
    if metadata["format_version"] != 1:
        raise ValueError("unsupported checkpoint format")
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    config.tie_word_embeddings = False
    # Construct on CPU so the nonpersistent RoPE buffers are initialized.
    model = AutoModelForCausalLM.from_config(
        config, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    for row in metadata["linears"]:
        parent_name, _, child = row["name"].rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(
            parent,
            child,
            QuantLinear(
                row["in_features"],
                row["out_features"],
                row["group_size"],
                row["bias"],
                configs=row.get("configs"),
            ),
        )
    state = torch.load(
        folder / "quantized_state.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state, strict=True)
    del state
    if (folder / "generation_config.json").exists():
        model.generation_config = GenerationConfig.from_pretrained(
            folder, local_files_only=True
        )
    # Keep scale buffers in FP16 when moving to the target device.
    return model.to(device=device).eval()
