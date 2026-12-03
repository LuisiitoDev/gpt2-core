from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from gpt2_core.config.model_config import GPT2Config
from gpt2_core.models.gpt2 import GPT2
from gpt2_core.utils.checkpoint import load_gpt2_checkpoint

CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[1]
    / "checkpoints"
    / "gpt2-small"
    / "model.safetensors"
)

@pytest.mark.integration
def test_load_gpt2_checkpoint():
    if not CHECKPOINT_PATH.is_file():
        pytest.skip(
            "Download GPT-2 Small before running this checkpoint integration test."
        )

    config = GPT2Config()
    model = GPT2(config)

    report = load_gpt2_checkpoint(model, str(CHECKPOINT_PATH))

    # GPT-2 uses the same vocabulary vectors for input embeddings and output logits.
    assert torch.equal(
        model.embeddings.token_embeddings.weight,
        model.lm_head.weight,
    )

    # Confirm a loaded parameter exactly matches its checkpoint tensor.
    with safe_open(str(CHECKPOINT_PATH), framework="pt", device="cpu") as checkpoint:
        expected_embedding = checkpoint.get_tensor("wte.weight")
        assert torch.equal(
            model.embeddings.token_embeddings.weight.cpu(),
            expected_embedding,
        )

    assert torch.isfinite(
        model.transformer_blocks[0].attention.query.weight
    ).all()

    assert len(model.transformer_blocks) == 12
    assert report.parameter_tensors_loaded == 148
    assert report.transformer_blocks_loaded == 12
    assert report.causal_mask_buffers_verified == 12


def _small_config():
    return GPT2Config(
        vocab_size=16,
        context_length=4,
        embedding_dim=8,
        num_layers=2,
        num_heads=2,
        dropout=0.0,
    )


def _make_synthetic_checkpoint(config):
    """Create small source-shaped tensors for testing checkpoint loading."""
    hidden_size = config.embedding_dim
    feed_forward_size = hidden_size * 4
    checkpoint = {
        "wte.weight": torch.randn(config.vocab_size, hidden_size),
        "wpe.weight": torch.randn(config.context_length, hidden_size),
        "ln_f.weight": torch.randn(hidden_size),
        "ln_f.bias": torch.randn(hidden_size),
    }

    for block_index in range(config.num_layers):
        prefix = f"h.{block_index}."

        # The source stores all three attention projections side by side.
        checkpoint[prefix + "attn.c_attn.weight"] = torch.randn(
            hidden_size,
            hidden_size * 3,
        )
        checkpoint[prefix + "attn.c_attn.bias"] = torch.randn(hidden_size * 3)

        # In this saved mask, 1 means a token is allowed to attend to that position.
        checkpoint[prefix + "attn.bias"] = torch.tril(
            torch.ones(
                1,
                1,
                config.context_length,
                config.context_length,
            )
        )

        checkpoint[prefix + "attn.c_proj.weight"] = torch.randn(
            hidden_size,
            hidden_size,
        )
        checkpoint[prefix + "attn.c_proj.bias"] = torch.randn(hidden_size)
        checkpoint[prefix + "ln_1.weight"] = torch.randn(hidden_size)
        checkpoint[prefix + "ln_1.bias"] = torch.randn(hidden_size)
        checkpoint[prefix + "ln_2.weight"] = torch.randn(hidden_size)
        checkpoint[prefix + "ln_2.bias"] = torch.randn(hidden_size)
        checkpoint[prefix + "mlp.c_fc.weight"] = torch.randn(
            hidden_size,
            feed_forward_size,
        )
        checkpoint[prefix + "mlp.c_fc.bias"] = torch.randn(feed_forward_size)
        checkpoint[prefix + "mlp.c_proj.weight"] = torch.randn(
            feed_forward_size,
            hidden_size,
        )
        checkpoint[prefix + "mlp.c_proj.bias"] = torch.randn(hidden_size)

    return checkpoint


def _save_synthetic_checkpoint(tmp_path, checkpoint):
    checkpoint_path = tmp_path / "synthetic.safetensors"
    save_file(checkpoint, str(checkpoint_path))
    return checkpoint_path


def test_loads_small_checkpoint_and_transposes_qkv_weight(tmp_path):
    config = _small_config()
    model = GPT2(config)
    checkpoint = _make_synthetic_checkpoint(config)
    checkpoint_path = _save_synthetic_checkpoint(tmp_path, checkpoint)

    report = load_gpt2_checkpoint(model, str(checkpoint_path))

    expected_query_weight = checkpoint["h.0.attn.c_attn.weight"].chunk(
        3,
        dim=1,
    )[0].T
    torch.testing.assert_close(
        model.transformer_blocks[0].attention.query.weight,
        expected_query_weight,
    )
    assert report.parameter_tensors_loaded == 28
    assert report.transformer_blocks_loaded == 2
    assert report.causal_mask_buffers_verified == 2


def test_rejects_checkpoint_with_missing_key(tmp_path):
    config = _small_config()
    model = GPT2(config)
    checkpoint = _make_synthetic_checkpoint(config)
    checkpoint.pop("h.0.ln_1.bias")
    checkpoint_path = _save_synthetic_checkpoint(tmp_path, checkpoint)

    with pytest.raises(ValueError, match="missing keys"):
        load_gpt2_checkpoint(model, str(checkpoint_path))


def test_rejects_checkpoint_with_unexpected_key(tmp_path):
    config = _small_config()
    model = GPT2(config)
    checkpoint = _make_synthetic_checkpoint(config)
    checkpoint["unexpected.weight"] = torch.randn(1)
    checkpoint_path = _save_synthetic_checkpoint(tmp_path, checkpoint)

    with pytest.raises(ValueError, match="unexpected keys"):
        load_gpt2_checkpoint(model, str(checkpoint_path))


def test_rejects_checkpoint_with_wrong_tensor_shape(tmp_path):
    config = _small_config()
    model = GPT2(config)
    checkpoint = _make_synthetic_checkpoint(config)
    checkpoint["wte.weight"] = torch.randn(config.vocab_size, config.embedding_dim - 1)
    checkpoint_path = _save_synthetic_checkpoint(tmp_path, checkpoint)

    with pytest.raises(ValueError, match="Shape mismatch"):
        load_gpt2_checkpoint(model, str(checkpoint_path))


def test_rejects_checkpoint_with_incompatible_causal_mask(tmp_path):
    config = _small_config()
    model = GPT2(config)
    checkpoint = _make_synthetic_checkpoint(config)
    checkpoint["h.0.attn.bias"][0, 0, 0, 1] = 1
    checkpoint_path = _save_synthetic_checkpoint(tmp_path, checkpoint)

    with pytest.raises(ValueError, match="causal mask"):
        load_gpt2_checkpoint(model, str(checkpoint_path))
