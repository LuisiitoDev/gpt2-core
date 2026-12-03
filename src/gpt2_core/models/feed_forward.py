
import torch
import torch.nn as nn

from gpt2_core.config.model_config import GPT2Config


class GPT2FeedForward(nn.Module):
    """Transform each token's hidden vector with a small multilayer network.

    The feed-forward network acts independently at every sequence position:
    it expands the hidden width, applies a non-linear activation, and projects
    back to the original width. It does not mix information between positions;
    attention handles that. Input and output shapes are both
    ``(batch_size, sequence_length, embedding_dim)``.

    The activation matches GPT-2's ``gelu_new`` approximation:
    ``0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x**3)))``.
    """

    def __init__(self, config: GPT2Config):
        """Create the expansion, activation, projection, and dropout layers.

        Args:
            config: Model settings that provide the hidden width and dropout rate.
        """
        super().__init__()

        # GPT-2 expands each token vector to four times its original width.
        hidden_dim = config.embedding_dim * 4

        self.layers = nn.Sequential(
            # Expand the feature dimension so the network can build richer features.
            nn.Linear(config.embedding_dim, hidden_dim),
            # GPT-2's gelu_new tanh approximation adds the non-linearity.
            nn.GELU(approximate="tanh"),
            # Return to the model width so this output can rejoin the transformer.
            nn.Linear(hidden_dim, config.embedding_dim),
            # Regularize the projected features during training.
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the network to the last dimension of each token vector.

        Args:
            x: Hidden states shaped ``(batch_size, sequence_length, embedding_dim)``.

        Returns:
            Transformed hidden states with the same shape as ``x``.
        """
        return self.layers(x)
