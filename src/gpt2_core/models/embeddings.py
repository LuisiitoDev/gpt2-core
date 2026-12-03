import torch
import torch.nn as nn

from gpt2_core.config.model_config import GPT2Config

class GPT2Embeddings(nn.Module):
    """Turn token IDs into the vectors that enter the GPT-2 transformer.

    Each input token is represented by adding two learned vectors:
    one for the token itself and one for its position in the sequence.
    For input shaped ``(batch_size, sequence_length)``, this module returns
    embeddings shaped ``(batch_size, sequence_length, embedding_dim)``.
    """

    def __init__(self, config: GPT2Config):
        """Create the token table, position table, and dropout layer.

        Args:
            config: Model settings that determine the vocabulary size,
                maximum context length, embedding width, and dropout rate.
        """
        super().__init__()

        # Map every vocabulary ID to a trainable vector of embedding_dim values.
        self.token_embeddings = nn.Embedding(
            config.vocab_size,
            config.embedding_dim
        )

        # Store one trainable vector for each allowed sequence position.
        self.position_embeddings = nn.Embedding(
            config.context_length,
            config.embedding_dim
        )

        # Randomly zero some values during training to reduce overfitting.
        # PyTorch disables dropout automatically when the model is in eval mode.
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Build token-plus-position vectors for a batch of sequences.

        Args:
            input_ids: Integer token IDs shaped
                ``(batch_size, sequence_length)``.

        Returns:
            Combined embeddings shaped
            ``(batch_size, sequence_length, embedding_dim)``.

        Raises:
            ValueError: If a sequence is longer than the configured context.
        """
        # The second dimension is the number of positions needed in this batch.
        batch_size, sequence_length = input_ids.shape

        # Position IDs are table indices, so they must fit in the position table.
        if sequence_length > self.position_embeddings.num_embeddings:
            raise ValueError("Sequence length exceeds context length.")

        # GPT-2 uses zero-based positions: 0, 1, ..., sequence_length - 1.
        # Keep these IDs on the same device as input_ids to avoid device mismatches.
        position_ids = torch.arange(
            sequence_length,
            device=input_ids.device
        ).unsqueeze(0)  # Shape: (1, sequence_length), shared across the batch.

        # Look up a learned vector for each token ID and each position ID.
        token_embeddings = self.token_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)

        # The position vectors broadcast across the batch dimension when added.
        embeddings = token_embeddings + position_embeddings

        # Apply dropout to the combined vectors before passing them to the model.
        return self.dropout(embeddings)