from dataclasses import dataclass

@dataclass
class GPT2Config:
    """GPT-2 Small defaults, matching its standard model dimensions."""

    vocab_size: int = 50257  # GPT-2 tokenizer vocabulary size, including its end-of-text token.
    context_length: int = 1024  # Maximum number of token positions supported by GPT-2 Small.
    embedding_dim: int = 768  # Hidden width used by GPT-2 Small for each token representation.
    num_layers: int = 12  # Number of transformer blocks; this is the Small model's depth.
    num_heads: int = 12  # 12 heads split the 768-wide representation into 64 dimensions each.
    dropout: float = 0.1  # Standard training-time dropout to reduce overfitting.
    layer_norm_epsilon: float = 1e-5  # Stabilizes LayerNorm when its variance is near zero.