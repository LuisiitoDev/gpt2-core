import pytest

from gpt2_core.tokenizer.gpt2_tokenizer import GPT2TokenizerWrapper


@pytest.fixture
def tokenizer():
    return GPT2TokenizerWrapper()


def test_tokenizer_loads(tokenizer):
    assert tokenizer.tokenizer is not None


def test_vocabulary_size(tokenizer):
    assert tokenizer.get_vocab_size() == 50257


def test_encode_returns_token_ids(tokenizer):
    text = "The planet earth is beautiful."

    token_ids = tokenizer.encode(text)

    assert isinstance(token_ids, list)
    assert len(token_ids) > 0
    assert all(isinstance(token_id, int) for token_id in token_ids)


def test_decode_reconstructs_original_text(tokenizer):
    text = "The planet earth is beautiful."

    token_ids = tokenizer.encode(text)
    decoded_text = tokenizer.decode(token_ids)

    assert decoded_text == text


def test_encode_empty_string(tokenizer):
    assert tokenizer.encode("") == []


def test_encode_invalid_input(tokenizer):
    with pytest.raises(TypeError):
        tokenizer.encode(None)


def test_decode_invalid_input(tokenizer):
    with pytest.raises(TypeError):
        tokenizer.decode("invalid")


def test_tokenizer_handles_special_characters(tokenizer):
    text = "Hello! How are you? @Python #AI"

    token_ids = tokenizer.encode(text)
    decoded_text = tokenizer.decode(token_ids)

    assert decoded_text == text
