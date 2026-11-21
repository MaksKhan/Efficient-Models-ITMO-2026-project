"""PPL tests detect shift, overlap and last-window weighting mistakes."""

import math
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from llm_int4.evaluation import evaluation_windows, perplexity


@pytest.mark.parametrize("length", [2, 2048, 2049, 3072, 3073])
def test_all_targets_once(length):
    targets = [i for a, b, t in evaluation_windows(length) for i in range(t, b)]
    assert targets == list(range(1, length))


class ToyModel(nn.Module):
    def __init__(self, uniform):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.uniform = uniform

    @property
    def model(self):
        return self.decoder

    def decoder(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))

    def lm_head(self, hidden):
        if self.uniform:
            return torch.zeros((len(hidden), 7))
        return hidden * torch.arange(7).float()[None, :] / 10


@pytest.mark.parametrize("length", [3, 8, 9, 13, 20])
def test_uniform_ppl(length):
    model = ToyModel(True)
    tokens = (torch.arange(length) % 7)[None, :]
    result = perplexity(model, tokens, window=8, stride=4, head_chunk=3)
    assert result["predicted_tokens"] == length - 1
    assert result["perplexity"] == pytest.approx(7, rel=1e-6)


def test_nonuniform_tail_is_token_weighted():
    model = ToyModel(False)
    tokens = (torch.arange(13) % 7)[None, :]
    logits = (
        tokens[:, :-1].float().reshape(-1, 1) * torch.arange(7).float()[None, :] / 10
    )
    expected = torch.nn.functional.cross_entropy(
        logits, tokens[:, 1:].reshape(-1)
    ).exp()
    actual = perplexity(model, tokens, window=8, stride=4, head_chunk=3)
    assert actual["perplexity"] == pytest.approx(float(expected), rel=1e-6)
