import pytest
import torch
import torch.nn as nn

from gpt2_core.config.model_config import GPT2Config
from gpt2_core.models.transformer_block import GPT2TransformerBlock


@pytest.fixture
def config():
    return GPT2Config()


@pytest.fixture
def transformer_block(config):
    return GPT2TransformerBlock(config)


def test_transformer_block_output_shape(transformer_block):
    x = torch.randn(2, 10, 768)

    output = transformer_block(x)

    assert output.shape == (2, 10, 768)


def test_transformer_block_output_is_tensor(transformer_block):
    x = torch.randn(1, 5, 768)

    output = transformer_block(x)

    assert isinstance(output, torch.Tensor)


def test_transformer_block_supports_single_token(transformer_block):
    x = torch.randn(1, 1, 768)

    output = transformer_block(x)

    assert output.shape == (1, 1, 768)


def test_transformer_block_has_two_layer_norms(transformer_block):
    assert isinstance(transformer_block.layer_norm_1, nn.LayerNorm)
    assert isinstance(transformer_block.layer_norm_2, nn.LayerNorm)


def test_transformer_block_preserves_embedding_dimension(transformer_block):
    assert transformer_block.layer_norm_1.normalized_shape[0] == 768
    assert transformer_block.layer_norm_2.normalized_shape[0] == 768


def test_transformer_block_has_independent_attention_and_ffn(
    transformer_block,
):
    assert transformer_block.attention is not None
    assert transformer_block.feed_forward is not None
