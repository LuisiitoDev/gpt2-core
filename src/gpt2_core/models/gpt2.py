
import torch
from torch import nn

from gpt2_core.config.model_config import GPT2Config
from gpt2_core.models.embeddings import GPT2Embeddings
from gpt2_core.models.transformer_block import GPT2TransformerBlock


class GPT2(nn.Module):
    """Decoder-only GPT-2 language model that maps token IDs to vocabulary scores.

    The model embeds the input tokens, processes them through a stack of
    transformer blocks, normalizes the final hidden states, and projects each
    position to one score (logit) per vocabulary token.
    """

    def __init__(self, config: GPT2Config):
        """Build the model layers from the supplied GPT-2 configuration.

        Args:
            config: Model dimensions, layer count, vocabulary size, context
                length, and normalization settings.
        """
        super().__init__()

        # Keep the configuration available to callers such as text generation,
        # which needs the model's vocabulary and maximum context length.
        self.config = config

        # Convert token IDs into learned token-plus-position vectors.
        self.embeddings = GPT2Embeddings(config)

        # Stack independently parameterized transformer blocks.
        self.transformer_blocks = nn.ModuleList(
            [
                GPT2TransformerBlock(config)
                for _ in range(config.num_layers)
            ]
        )

        # Normalize the hidden states after the final transformer block.
        self.final_layer_norm = nn.LayerNorm(
            config.embedding_dim,
            eps=config.layer_norm_epsilon
        )

        # Produce a vocabulary-sized score vector for every input position.
        self.lm_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

        # Share the output projection's weights with the token embedding table.
        # This is weight tying: input tokens and predicted tokens use the same
        # learned vocabulary vectors, and the model stores fewer parameters.
        self.lm_head.weight = self.embeddings.token_embeddings.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return vocabulary logits for every position in a batch.

        Args:
            input_ids: Token IDs shaped
                ``(batch_size, sequence_length)``.

        Returns:
            Unnormalized vocabulary scores shaped
            ``(batch_size, sequence_length, vocab_size)``. The scores at each
            position can be used to predict the next token.

        Raises:
            ValueError: If ``input_ids`` is not a two-dimensional tensor.
        """
        # Token IDs must have one sequence dimension and one batch dimension.
        if input_ids.ndim != 2:
            raise ValueError(
                "Input IDs must have shape [batch_size, sequence_length]."
            )

        # Start with token and position information in the model's hidden width.
        x = self.embeddings(input_ids)

        # Each block updates the hidden states with causal attention and an MLP.
        for block in self.transformer_blocks:
            x = block(x)

        # Normalize once more before converting hidden states into vocabulary scores.
        x = self.final_layer_norm(x)

        # Return logits, not probabilities; softmax can be applied by the caller.
        logits = self.lm_head(x)

        return logits
