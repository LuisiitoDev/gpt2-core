
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load as load_safetensors
from torch import nn

from gpt2_core.models.gpt2 import GPT2
from gpt2_core.models.transformer_block import GPT2TransformerBlock


@dataclass(frozen=True)
class CheckpointLoadReport:
    """Summary of checkpoint tensors loaded and buffers verified."""

    checkpoint_path: str
    parameter_tensors_loaded: int
    transformer_blocks_loaded: int
    causal_mask_buffers_verified: int

    def __str__(self) -> str:
        return (
            f"Loaded {self.parameter_tensors_loaded} parameter tensors into "
            f"{self.transformer_blocks_loaded} transformer blocks and verified "
            f"{self.causal_mask_buffers_verified} causal masks from "
            f"{self.checkpoint_path}."
        )


def _expected_checkpoint_keys(block_count: int) -> set[str]:
    """List every parameter and causal-mask key expected from GPT-2 Small."""
    expected_keys = {
        "wte.weight",
        "wpe.weight",
        "ln_f.weight",
        "ln_f.bias",
    }

    block_suffixes = (
        "attn.bias",
        "attn.c_attn.weight",
        "attn.c_attn.bias",
        "attn.c_proj.weight",
        "attn.c_proj.bias",
        "ln_1.weight",
        "ln_1.bias",
        "ln_2.weight",
        "ln_2.bias",
        "mlp.c_fc.weight",
        "mlp.c_fc.bias",
        "mlp.c_proj.weight",
        "mlp.c_proj.bias",
    )

    for block_index in range(block_count):
        prefix = f"h.{block_index}."
        expected_keys.update(
            f"{prefix}{suffix}"
            for suffix in block_suffixes
        )

    return expected_keys


def _validate_checkpoint_keys(
    checkpoint: dict[str, torch.Tensor],
    expected_keys: set[str],
) -> None:
    """Reject missing or extra keys instead of silently loading a partial model."""
    actual_keys = set(checkpoint)
    missing_keys = sorted(expected_keys - actual_keys)
    unexpected_keys = sorted(actual_keys - expected_keys)

    if missing_keys or unexpected_keys:
        problems = []
        if missing_keys:
            problems.append(f"missing keys: {missing_keys}")
        if unexpected_keys:
            problems.append(f"unexpected keys: {unexpected_keys}")
        raise ValueError("Invalid GPT-2 checkpoint; " + "; ".join(problems))


def _validate_causal_mask(
    checkpoint_mask: torch.Tensor,
    block: GPT2TransformerBlock,
    block_index: int,
) -> None:
    """Confirm a saved allowed-position mask matches our future-position mask."""
    context_length = block.attention.causal_mask.size(0)
    expected_shape = (1, 1, context_length, context_length)

    if tuple(checkpoint_mask.shape) != expected_shape:
        raise ValueError(
            f"Invalid causal mask for block {block_index}: "
            f"expected shape {expected_shape}, "
            f"received {tuple(checkpoint_mask.shape)}"
        )

    # Hugging Face stores 1 for allowed positions and 0 for future positions.
    # Our model stores the inverse as a 2D boolean mask: True means "hide".
    is_binary = (checkpoint_mask == 0) | (checkpoint_mask == 1)
    if not torch.all(is_binary).item():
        raise ValueError(
            f"Invalid causal mask for block {block_index}: expected only 0 and 1."
        )

    expected_allowed_positions = (
        ~block.attention.causal_mask
    ).view(1, 1, context_length, context_length)
    expected_allowed_positions = expected_allowed_positions.to(
        device=checkpoint_mask.device,
        dtype=checkpoint_mask.dtype,
    )

    if not torch.equal(checkpoint_mask, expected_allowed_positions):
        raise ValueError(
            f"Invalid causal mask for block {block_index}: "
            "saved mask does not match the model's causal mask."
        )


def _copy_tensor(
    target: torch.Tensor | None,
    source: torch.Tensor,
    name: str,
) -> None:
    """Validate and copy one checkpoint tensor into a model parameter."""
    if target is None:
        raise ValueError(f"Model parameter {name} is not configured.")

    if target.shape != source.shape:
        raise ValueError(
            f"Shape mismatch for {name}: "
            f"expected {tuple(target.shape)}, "
            f"received {tuple(source.shape)}"
        )

    # Checkpoint tensors are fixed values, so this copy should not enter autograd.
    with torch.no_grad():
        target.copy_(
            source.to(
                device=target.device,
                dtype=target.dtype,
            )
        )


def _copy_linear(
    target_weight: torch.Tensor,
    target_bias: torch.Tensor | None,
    source_weight: torch.Tensor,
    source_bias: torch.Tensor,
    name: str,
) -> None:
    """Copy a GPT-2 Conv1D projection into the equivalent PyTorch Linear layer."""
    # GPT-2 Conv1D stores weights as (input, output); nn.Linear stores them as
    # (output, input), so transpose the checkpoint weight before copying it.
    _copy_tensor(
        target_weight,
        source_weight.T.contiguous(),
        f"{name}.weight",
    )
    _copy_tensor(target_bias, source_bias, f"{name}.bias")


def _copy_layer_norm(
    target: nn.LayerNorm,
    checkpoint: dict[str, torch.Tensor],
    prefix: str,
) -> None:
    """Copy the scale and offset for one LayerNorm from its checkpoint keys."""
    _copy_tensor(
        target.weight,
        checkpoint[f"{prefix}.weight"],
        f"{prefix}.weight",
    )
    _copy_tensor(
        target.bias,
        checkpoint[f"{prefix}.bias"],
        f"{prefix}.bias",
    )


def _load_transformer_block(
    block: GPT2TransformerBlock,
    checkpoint: dict[str, torch.Tensor],
    index: int,
) -> None:
    """Load the attention, normalization, and MLP weights for one block."""
    prefix = f"h.{index}."

    # The source checkpoint combines query, key, and value into one projection.
    # Split the output channels and biases into the three local Linear layers.
    qkv_weight = checkpoint[f"{prefix}attn.c_attn.weight"]
    qkv_bias = checkpoint[f"{prefix}attn.c_attn.bias"]
    query_weight, key_weight, value_weight = qkv_weight.chunk(3, dim=1)
    query_bias, key_bias, value_bias = qkv_bias.chunk(3, dim=0)

    for layer, weight, bias, name in (
        (block.attention.query, query_weight, query_bias, "query"),
        (block.attention.key, key_weight, key_bias, "key"),
        (block.attention.value, value_weight, value_bias, "value"),
    ):
        _copy_linear(
            layer.weight,
            layer.bias,
            weight,
            bias,
            f"{prefix}{name}",
        )

    # Attention output projection maps the combined head output back to model width.
    _copy_linear(
        block.attention.output_projection.weight,
        block.attention.output_projection.bias,
        checkpoint[f"{prefix}attn.c_proj.weight"],
        checkpoint[f"{prefix}attn.c_proj.bias"],
        f"{prefix}attention output",
    )

    # Each LayerNorm has a learned scale and offset for every hidden feature.
    _copy_layer_norm(block.layer_norm_1, checkpoint, f"{prefix}ln_1")
    _copy_layer_norm(block.layer_norm_2, checkpoint, f"{prefix}ln_2")

    # The MLP expands each token's features, then projects them back to model width.
    _copy_linear(
        block.feed_forward.layers[0].weight,
        block.feed_forward.layers[0].bias,
        checkpoint[f"{prefix}mlp.c_fc.weight"],
        checkpoint[f"{prefix}mlp.c_fc.bias"],
        f"{prefix}mlp.c_fc",
    )
    _copy_linear(
        block.feed_forward.layers[2].weight,
        block.feed_forward.layers[2].bias,
        checkpoint[f"{prefix}mlp.c_proj.weight"],
        checkpoint[f"{prefix}mlp.c_proj.bias"],
        f"{prefix}mlp.c_proj",
    )


def load_gpt2_checkpoint(
    model: GPT2,
    checkpoint_path: str,
) -> CheckpointLoadReport:
    """Load GPT-2 safetensors weights into this model.

    The checkpoint is expected to use the original GPT-2 parameter names,
    such as ``wte.weight``, ``h.0.attn.c_attn.weight``, and ``ln_f.weight``.

    Returns:
        A summary of learned tensors copied, transformer blocks loaded, and
        causal-mask buffers verified.
    """
    # Read the whole file into memory before parsing. load_file() memory-maps
    # the file, and touching every page of a memory-mapped 500 MB checkpoint
    # cost several seconds on first access; a plain read plus parse is far
    # faster. Tensors stay on CPU so the checkpoint need not fit on the model's device.
    checkpoint = load_safetensors(Path(checkpoint_path).read_bytes())

    expected_keys = _expected_checkpoint_keys(len(model.transformer_blocks))
    _validate_checkpoint_keys(checkpoint, expected_keys)

    # These buffers are stored in the checkpoint, but our model builds its own
    # mask from context_length. Verify them before loading any learned weights.
    for block_index, block in enumerate(model.transformer_blocks):
        checkpoint_mask = checkpoint[f"h.{block_index}.attn.bias"]
        _validate_causal_mask(checkpoint_mask, block, block_index)

    # Copy token and position embedding tables (wte and wpe, respectively).
    _copy_tensor(
        model.embeddings.token_embeddings.weight,
        checkpoint["wte.weight"],
        "token embeddings",
    )
    _copy_tensor(
        model.embeddings.position_embeddings.weight,
        checkpoint["wpe.weight"],
        "position embeddings",
    )

    # Load each source block into the matching block in our model.
    for index, block in enumerate(model.transformer_blocks):
        _load_transformer_block(block, checkpoint, index)

    # Apply the checkpoint's final normalization parameters.
    _copy_layer_norm(model.final_layer_norm, checkpoint, "ln_f")

    # The language-model head shares its weight with token embeddings, so it
    # needs no separate copy.
    causal_mask_keys = {
        f"h.{block_index}.attn.bias"
        for block_index in range(len(model.transformer_blocks))
    }
    parameter_tensor_count = len(expected_keys - causal_mask_keys)

    return CheckpointLoadReport(
        checkpoint_path=checkpoint_path,
        parameter_tensors_loaded=parameter_tensor_count,
        transformer_blocks_loaded=len(model.transformer_blocks),
        causal_mask_buffers_verified=len(causal_mask_keys),
    )
