
import torch
import torch.nn as nn

from gpt2_core.config.model_config import GPT2Config
from gpt2_core.models.attention import GPT2Attention
from gpt2_core.models.feed_forward import GPT2FeedForward


class GPT2TransformerBlock(nn.Module):
    """One GPT-2 block that updates token representations with two sublayers.

    The block first applies causal self-attention, then a feed-forward network.
    Before each sublayer it normalizes the hidden states, and after each one it
    adds a residual connection. The input and output shape is
    ``(batch_size, sequence_length, embedding_dim)``.
    """

    def __init__(self, config: GPT2Config):
        """Create the normalization, attention, and feed-forward layers.

        Args:
            config: Shared model settings used by the block's sublayers.
        """
        super().__init__()

        # Normalize each token's feature vector before attention (pre-layer norm).
        self.layer_norm_1 = nn.LayerNorm(
            config.embedding_dim,
            eps=config.layer_norm_epsilon
        )

        # Lets each token combine information from itself and earlier tokens.
        self.attention = GPT2Attention(config)

        # Normalize again before the per-token feed-forward network.
        self.layer_norm_2 = nn.LayerNorm(
            config.embedding_dim,
            eps=config.layer_norm_epsilon
        )

        # Transforms each token independently without mixing sequence positions.
        self.feed_forward = GPT2FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply attention and feed-forward transformations with residuals.

        Args:
            x: Hidden states shaped
                ``(batch_size, sequence_length, embedding_dim)``.

        Returns:
            Updated hidden states with the same shape as ``x``.
        """
        # Attention uses normalized inputs. Add its result to the original x so
        # the block preserves a direct path for existing information and gradients.
        normalized_x = self.layer_norm_1(x)
        attention_output = self.attention(normalized_x)
        x = x + attention_output

        # Repeat the pre-normalize, transform, and residual-add pattern for the
        # feed-forward network. Its result has the same shape as x.
        normalized_x = self.layer_norm_2(x)
        feed_forward_output = self.feed_forward(normalized_x)
        x = x + feed_forward_output

        return x
