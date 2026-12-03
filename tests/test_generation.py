from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gpt2_core.generation.generator import (
    _apply_top_k,
    _apply_top_p,
    generate_text,
)


class StubTokenizer:
    """Tiny tokenizer that represents each whitespace-separated number as an ID."""

    def __init__(self):
        self.tokenizer = SimpleNamespace(eos_token_id=9)

    def encode(self, text):
        return [int(token_id) for token_id in text.split()]

    def decode(self, token_ids, skip_special_tokens=False):
        if skip_special_tokens:
            token_ids = [
                token_id for token_id in token_ids
                if token_id != self.tokenizer.eos_token_id
            ]
        return " ".join(str(token_id) for token_id in token_ids)


class ScheduledLogitModel(nn.Module):
    """Return a known next-token score row at each generation step."""

    def __init__(self, logit_schedule, context_length=8, vocab_size=10):
        super().__init__()
        self.config = SimpleNamespace(
            context_length=context_length,
            vocab_size=vocab_size,
        )
        self.device_anchor = nn.Parameter(torch.zeros(()))
        self.logit_schedule = logit_schedule
        self.input_shapes = []
        self.inference_mode_states = []
        self.eval()

    def forward(self, input_ids):
        self.input_shapes.append(tuple(input_ids.shape))
        self.inference_mode_states.append(torch.is_inference_mode_enabled())

        # Step zero receives the prompt; each later step also sees generated IDs.
        step = min(input_ids.shape[1] - 1, len(self.logit_schedule) - 1)
        next_token_logits = torch.tensor(
            self.logit_schedule[step],
            dtype=torch.float32,
            device=input_ids.device,
        )
        return next_token_logits.view(1, 1, -1).expand(
            input_ids.shape[0],
            input_ids.shape[1],
            -1,
        )


def logits_for(token_id, vocabulary_size=10):
    logits = [-10.0] * vocabulary_size
    logits[token_id] = 10.0
    return logits


def test_greedy_generation_appends_the_highest_scoring_token():
    model = ScheduledLogitModel([logits_for(2), logits_for(3)])

    result = generate_text(
        model,
        StubTokenizer(),
        prompt="1",
        max_new_tokens=2,
    )

    assert result == "1 2 3"
    assert model.input_shapes == [(1, 1), (1, 2)]
    assert all(model.inference_mode_states)
    assert not model.training


def test_generation_stops_when_eos_is_predicted():
    model = ScheduledLogitModel(
        [logits_for(2), logits_for(9), logits_for(3)]
    )

    result = generate_text(
        model,
        StubTokenizer(),
        prompt="1",
        max_new_tokens=5,
    )

    assert result == "1 2"
    assert len(model.input_shapes) == 2


def test_generation_rejects_sequences_past_context_length():
    model = ScheduledLogitModel(
        [logits_for(2)],
        context_length=3,
    )

    with pytest.raises(ValueError, match="context length"):
        generate_text(
            model,
            StubTokenizer(),
            prompt="1",
            max_new_tokens=3,
        )


def test_generation_rejects_an_empty_prompt():
    model = ScheduledLogitModel([logits_for(2)])

    with pytest.raises(ValueError, match="at least one token"):
        generate_text(model, StubTokenizer(), prompt="")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_new_tokens": -1}, "cannot be negative"),
        ({"temperature": 0.0}, "temperature"),
        ({"top_k": 0}, "top_k"),
        ({"top_p": 0.0}, "top_p"),
        ({"top_p": 1.1}, "top_p"),
        ({"eos_token_id": 10}, "eos_token_id"),
    ],
)
def test_generation_rejects_invalid_options(options, message):
    model = ScheduledLogitModel([logits_for(2)])
    generation_options = {"max_new_tokens": 1, **options}

    with pytest.raises(ValueError, match=message):
        generate_text(
            model,
            StubTokenizer(),
            prompt="1",
            **generation_options,
        )


def test_top_k_keeps_only_the_k_highest_scoring_tokens():
    logits = torch.tensor([[0.0, 5.0, 4.0, 3.0]])

    filtered_logits = _apply_top_k(logits, top_k=2)

    assert torch.isfinite(filtered_logits).tolist() == [
        [False, True, True, False]
    ]


def test_top_p_keeps_the_smallest_prefix_reaching_the_probability():
    probabilities = torch.tensor([[0.7, 0.2, 0.1]])
    logits = probabilities.log()

    filtered_logits = _apply_top_p(logits, top_p=0.8)

    # 0.7 alone is below 0.8; adding 0.2 reaches 0.9, so 0.1 is removed.
    assert torch.isfinite(filtered_logits).tolist() == [
        [True, True, False]
    ]


def test_temperature_rescales_logits_before_sampling(monkeypatch):
    logits = torch.tensor([0.0, 1.0, 2.0] + [-10.0] * 7)
    model = ScheduledLogitModel([logits.tolist()])
    sampled_probabilities = {}

    def capture_probabilities(probabilities, num_samples):
        sampled_probabilities["values"] = probabilities.clone()
        return torch.tensor([[2]], device=probabilities.device)

    monkeypatch.setattr(torch, "multinomial", capture_probabilities)

    generate_text(
        model,
        StubTokenizer(),
        prompt="1",
        max_new_tokens=1,
        temperature=0.5,
        do_sample=True,
    )

    expected_probabilities = torch.softmax(logits / 0.5, dim=-1).unsqueeze(0)
    torch.testing.assert_close(
        sampled_probabilities["values"],
        expected_probabilities,
    )
