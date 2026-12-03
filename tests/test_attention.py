import pytest
import torch

from gpt2_core.config.model_config import GPT2Config
from gpt2_core.models.attention import GPT2Attention


@pytest.fixture
def config():
    return GPT2Config()


@pytest.fixture
def attention(config):
    return GPT2Attention(config)


def test_attention_output_shape(attention):
    x = torch.randn(2, 10, 768)

    output = attention(x)

    assert output.shape == (2, 10, 768)


def test_attention_output_is_tensor(attention):
    x = torch.randn(1, 5, 768)

    output = attention(x)

    assert isinstance(output, torch.Tensor)


def test_attention_supports_single_token(attention):
    x = torch.randn(1, 1, 768)

    output = attention(x)

    assert output.shape == (1, 1, 768)


def test_attention_rejects_excessive_sequence_length(attention):
    x = torch.randn(1, 1025, 768)

    with pytest.raises(ValueError):
        attention(x)


def test_attention_rejects_invalid_head_configuration():
    invalid_config = GPT2Config(
        embedding_dim=770,
        num_heads=12,
    )

    with pytest.raises(ValueError):
        GPT2Attention(invalid_config)


def test_causal_mask_blocks_future_positions(attention):
    mask = attention.causal_mask

    # The diagonal and past positions must remain unmasked.
    assert not mask[0, 0]
    assert not mask[1, 0]
    assert not mask[1, 1]

    # Future positions must be masked.
    assert mask[0, 1]
    assert mask[0, 2]
    assert mask[2, 3]
