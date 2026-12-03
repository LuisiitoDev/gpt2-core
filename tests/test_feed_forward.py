import math

import pytest
import torch

from gpt2_core.config.model_config import GPT2Config
from gpt2_core.models.feed_forward import GPT2FeedForward


@pytest.fixture
def config():
    return GPT2Config()


@pytest.fixture
def feed_forward(config):
    return GPT2FeedForward(config)


def test_feed_forward_output_shape(feed_forward):
    x = torch.randn(2, 10, 768)

    output = feed_forward(x)

    assert output.shape == (2, 10, 768)


def test_feed_forward_output_is_tensor(feed_forward):
    x = torch.randn(1, 5, 768)

    output = feed_forward(x)

    assert isinstance(output, torch.Tensor)


def test_feed_forward_supports_single_token(feed_forward):
    x = torch.randn(1, 1, 768)

    output = feed_forward(x)

    assert output.shape == (1, 1, 768)


def test_feed_forward_hidden_dimension(feed_forward):
    first_layer = feed_forward.layers[0]

    assert first_layer.in_features == 768
    assert first_layer.out_features == 3072


def test_feed_forward_output_dimension(feed_forward):
    second_layer = feed_forward.layers[2]

    assert second_layer.in_features == 3072
    assert second_layer.out_features == 768


def test_feed_forward_uses_gpt2_gelu_new_approximation(feed_forward):
    values = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

    # This explicit formula checks GPT-2's tanh approximation, not exact GELU.
    scale = math.sqrt(2.0 / math.pi)
    expected = 0.5 * values * (
        1.0
        + torch.tanh(scale * (values + 0.044715 * values.pow(3)))
    )
    actual = feed_forward.layers[1](values)

    torch.testing.assert_close(actual, expected)
