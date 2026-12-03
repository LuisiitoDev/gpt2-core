from transformers import GPT2Tokenizer


class GPT2TokenizerWrapper:
    """Wrapper around the pretrained GPT-2 tokenizer."""

    def __init__(
        self,
        model_name_or_path: str = "openai-community/gpt2",
    ):
        """Load the official GPT-2 tokenizer by name or from a local directory."""
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name_or_path)

    def encode(self, text: str) -> list[int]:
        """Convert text into GPT-2 token IDs."""
        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        return self.tokenizer.encode(text)

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
    ) -> str:
        """Convert token IDs back into text."""
        if not isinstance(token_ids, list):
            raise TypeError("Token IDs must be a list.")

        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def get_vocab_size(self) -> int:
        """Return the original GPT-2 vocabulary size."""
        return self.tokenizer.vocab_size