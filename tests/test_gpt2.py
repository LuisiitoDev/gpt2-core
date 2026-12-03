import pytest
import torch

from gpt2_core.config.model_config import GPT2Config
from gpt2_core.models.gpt2 import GPT2


@pytest.fixture
def config():
    return GPT2Config(
        vocab_size=100,
        context_length=16,
        embedding_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
    )


@pytest.fixture
def model(config):
    return GPT2(config)


def test_gpt2_output_shape(model):
    input_ids = torch.randint(0, 100, (2, 10))

    logits = model(input_ids)

    assert logits.shape == (2, 10, 100)


def test_gpt2_output_is_tensor(model):
    input_ids = torch.randint(0, 100, (1, 5))

    logits = model(input_ids)

    assert isinstance(logits, torch.Tensor)


def test_gpt2_creates_configured_number_of_blocks(model):
    assert len(model.transformer_blocks) == 2


def test_transformer_blocks_have_independent_parameters(model):
    first_block = model.transformer_blocks[0]
    second_block = model.transformer_blocks[1]

    assert (
        first_block.attention.query.weight.data_ptr()
        != second_block.attention.query.weight.data_ptr()
    )


def test_gpt2_ties_embedding_and_lm_head_weights(model):
    assert model.embeddings.token_embeddings.weight is model.lm_head.weight


def test_gpt2_rejects_invalid_input_dimensions(model):
    input_ids = torch.randint(0, 100, (10,))

    with pytest.raises(ValueError):
        model(input_ids)


def test_gpt2_causal_behavior(model):
    model.eval()

    first_input = torch.tensor([[10, 20, 30]])
    second_input = torch.tensor([[10, 20, 40]])

    with torch.no_grad():
        first_logits = model(first_input)
        second_logits = model(second_input)

    # Changing a future token must not affect previous positions.
    assert torch.allclose(
        first_logits[:, :2, :],
        second_logits[:, :2, :],
        atol=1e-5,
    )
