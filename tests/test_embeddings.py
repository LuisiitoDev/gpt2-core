import pytest
import torch

from gpt2_core.config.model_config import GPT2Config
from gpt2_core.models.embeddings import GPT2Embeddings


@pytest.fixture
def config():
    return GPT2Config()


@pytest.fixture
def embeddings(config):
    return GPT2Embeddings(config)


def test_embeddings_output_shape(embeddings):
    input_ids = torch.randint(0, 50257, (2, 10))

    output = embeddings(input_ids)

    assert output.shape == (2, 10, 768)


def test_embeddings_output_is_tensor(embeddings):
    input_ids = torch.randint(0, 50257, (1, 5))

    output = embeddings(input_ids)

    assert isinstance(output, torch.Tensor)


def test_embeddings_supports_single_token(embeddings):
    input_ids = torch.randint(0, 50257, (1, 1))

    output = embeddings(input_ids)

    assert output.shape == (1, 1, 768)


def test_embeddings_rejects_excessive_sequence_length(embeddings):
    input_ids = torch.randint(0, 50257, (1, 1025))

    with pytest.raises(ValueError):
        embeddings(input_ids)
