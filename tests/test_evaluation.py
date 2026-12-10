from types import SimpleNamespace

import pytest
import torch
from torch import nn

from llm_int4.evaluation import evaluation_windows, perplexity


@pytest.mark.parametrize("length", [2, 2048, 3073])
def test_all_targets_once(length):
    targets = [i for _, end, first in evaluation_windows(length) for i in range(first, end)]
    assert targets == list(range(1, length))


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    @property
    def model(self):
        return self.decoder

    def decoder(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))

    def lm_head(self, hidden):
        return hidden * torch.arange(7).float()[None, :] / 10


def test_nonuniform_tail_is_token_weighted():
    model = ToyModel()
    tokens = (torch.arange(13) % 7)[None, :]
    logits = (
        tokens[:, :-1].float().reshape(-1, 1) * torch.arange(7).float()[None, :] / 10
    )
    expected = torch.nn.functional.cross_entropy(
        logits, tokens[:, 1:].reshape(-1)
    ).exp()
    actual = perplexity(model, tokens, window=8, stride=4, head_chunk=3)
    assert actual["predicted_tokens"] == tokens.numel() - 1
    assert actual["perplexity"] == pytest.approx(float(expected), rel=1e-6)
