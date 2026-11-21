"""Token-weighted sliding-window perplexity with bounded logits memory."""

import math
import time

import torch
import torch.nn.functional as F


def evaluation_windows(length, window=2048, stride=1024):
    """Yield (context_begin, context_end, first_new_target), absolute indices.

    Causal prediction needs a preceding token, so token zero is never a target.
    The overlap provides context, but its targets are not scored twice.
    """
    if length < 2 or not 0 < stride < window:
        raise ValueError("require length>=2 and 0<stride<window")
    previous_end = 0
    for begin in range(0, length, stride):
        end = min(begin + window, length)
        first_target = max(previous_end, begin + 1)
        if first_target < end:
            yield begin, end, first_target
        previous_end = end
        if end == length:
            break


@torch.inference_mode()
def perplexity(
    model, tokens, *, window=2048, stride=1024, head_chunk=128, progress=None
):
    """Evaluate every target token exactly once; no chat template or KV cache.

    Both models use the same decoder and chunked lm_head protocol. Chunking
    only the independent vocabulary projection avoids materializing a full
    [2048,128256] FP32 logits tensor. CE and accumulated NLL use FP32/FP64.
    """
    device = next(model.parameters()).device
    length = tokens.shape[-1]
    total_nll = 0.0
    count = 0
    rows = []
    started = time.perf_counter()
    for index, (begin, end, target_start) in enumerate(
        evaluation_windows(length, window, stride)
    ):
        ids = tokens[:, begin:end].to(device)
        hidden = model.model(
            input_ids=ids, use_cache=False, return_dict=True
        ).last_hidden_state
        # hidden at position t predicts token t+1. Shift before counting, so a
        # masked overlap does not lose an extra token at each window boundary.
        local_start = target_start - begin - 1
        selected = hidden[:, local_start : end - begin - 1, :].reshape(
            -1, hidden.shape[-1]
        )
        targets = tokens[:, target_start:end].reshape(-1).to(device)
        nll = 0.0
        for offset in range(0, targets.numel(), head_chunk):
            logits = model.lm_head(selected[offset : offset + head_chunk])
            loss = F.cross_entropy(
                logits.float(), targets[offset : offset + head_chunk], reduction="sum"
            )
            nll += float(loss.double())
            del logits, loss
        count += targets.numel()
        total_nll += nll
        row = dict(
            window=index,
            begin=begin,
            end=end,
            first_target=target_start,
            targets=targets.numel(),
            nll=nll,
            cumulative_tokens=count,
            cumulative_ppl=math.exp(total_nll / count),
        )
        rows.append(row)
        if progress:
            progress(row)
        del ids, hidden, selected, targets
    if device.type == "cuda":
        torch.cuda.synchronize()
    assert count == length - 1, "PPL token counting omitted or duplicated targets"
    return dict(
        perplexity=math.exp(total_nll / count),
        mean_nll=total_nll / count,
        total_nll=total_nll,
        predicted_tokens=count,
        corpus_tokens=length,
        window=window,
        stride=stride,
        head_chunk=head_chunk,
        windows=rows,
        elapsed_seconds=time.perf_counter() - started,
    )
