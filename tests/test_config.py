from gpt2_core.config.model_config import GPT2Config


def test_default_configuration():
    config = GPT2Config()

    assert config.vocab_size == 50257
    assert config.context_length == 1024
    assert config.embedding_dim == 768
    assert config.num_layers == 12
    assert config.num_heads == 12


def test_custom_configuration():
    config = GPT2Config(
        embedding_dim=256,
        num_layers=4,
        num_heads=4,
    )

    assert config.embedding_dim == 256
    assert config.num_layers == 4
    assert config.num_heads == 4
