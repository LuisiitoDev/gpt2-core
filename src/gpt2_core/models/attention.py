
import torch
from torch import nn

from gpt2_core.config.model_config import GPT2Config


class GPT2Attention(nn.Module):
    """Apply multi-head causal self-attention to a batch of hidden states.

    Each token can attend to itself and earlier tokens, but never to future
    tokens. Inputs and outputs have shape
    ``(batch_size, sequence_length, embedding_dim)``.
    """

    def __init__(self, config: GPT2Config):
        """Create the query/key/value projections and causal attention mask.

        Args:
            config: Model settings for the hidden width, head count, maximum
                context length, and dropout rate.

        Raises:
            ValueError: If the hidden width cannot be divided evenly between
                the attention heads.
        """
        super().__init__()

        # Every attention head needs the same number of hidden dimensions.
        if config.embedding_dim % config.num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by number of heads."
            )

        # For GPT-2 Small, for example, 768 dimensions / 12 heads = 64 per head.
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads

        # Each input vector is projected into the information used to calculate
        # attention: queries ask what to look for, keys identify what is present,
        # and values contain the information that will be combined.
        self.query = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.key = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.value = nn.Linear(config.embedding_dim, config.embedding_dim)

        # Combine the concatenated head outputs back into the model's hidden width.
        self.output_projection = nn.Linear(
            config.embedding_dim,
            config.embedding_dim
        )

        # Drop attention probabilities and projected outputs during training.
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)

        # True marks a future token position that the current token must not see.
        # The strict upper triangle masks positions after each query position.
        causal_mask = torch.triu(
            torch.ones(
                config.context_length,
                config.context_length,
                dtype=torch.bool
            ),
            diagonal=1
        )

        # A buffer is not trained like a parameter and follows the module's device.
        self.register_buffer("causal_mask", causal_mask)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        """Reshape ``(batch, sequence, width)`` into ``(batch, heads, sequence, head_width)``."""
        batch_size, sequence_length, _ = tensor.shape

        # Separate the hidden width into one smaller vector per attention head.
        tensor = tensor.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        )

        # Put the head axis before sequence so each head attends independently.
        return tensor.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return self-attention outputs for ``x``.

        Args:
            x: Hidden states shaped ``(batch_size, sequence_length, embedding_dim)``.

        Returns:
            Hidden states of the same shape, updated with causal attention.

        Raises:
            ValueError: If the sequence is longer than the configured context.
        """
        batch_size, sequence_length, embedding_dim = x.shape

        # The causal mask only contains positions up to the configured context.
        if sequence_length > self.causal_mask.size(0):
            raise ValueError("Sequence length exceeds context length.")

        # Project each token into query, key, and value vectors, then split each
        # into heads. Each result has shape (batch, heads, sequence, head_dim).
        queries = self._split_heads(self.query(x))
        keys = self._split_heads(self.key(x))
        values = self._split_heads(self.value(x))

        # Compare each query with every key. Scaling keeps scores well-sized as
        # head_dim grows and gives scores shape (batch, heads, query, key).
        attention_scores = (
            queries @ keys.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        # Crop the full context mask to this sequence. Adding two leading axes
        # lets the same mask broadcast across all batches and attention heads.
        mask = self.causal_mask[:sequence_length, :sequence_length]
        attention_scores = attention_scores.masked_fill(
            mask.unsqueeze(0).unsqueeze(0),
            float("-inf")
        )

        # Normalize each query's scores over keys so they become attention
        # probabilities, then apply dropout to those probabilities in training.
        attention_weights = torch.softmax(attention_scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)

        # Use the probabilities to take a weighted sum of the value vectors.
        context = attention_weights @ values

        # Move heads next to the hidden dimension, then join them back into the
        # original width. contiguous() makes the transposed tensor safe to view.
        context = context.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, embedding_dim
        )

        # Mix information across heads and apply the final output dropout.
        output = self.output_projection(context)
        output = self.residual_dropout(output)

        return output
