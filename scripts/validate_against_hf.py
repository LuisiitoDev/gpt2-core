import argparse
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel

from gpt2_core.config.model_config import GPT2Config
from gpt2_core.models.gpt2 import GPT2
from gpt2_core.utils.checkpoint import load_gpt2_checkpoint

ABSOLUTE_TOLERANCE = 2e-4
RELATIVE_TOLERANCE = 1e-4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare this repository's GPT-2 logits with Hugging Face "
            "using the local GPT-2 Small checkpoint."
        )
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints/gpt2-small"),
        help="Directory containing model.safetensors and config.json.",
    )
    return parser.parse_args()


def build_test_inputs() -> list[tuple[str, torch.Tensor]]:
    """Create short, identical token-ID batches for both model implementations."""
    return [
        ("one token", torch.tensor([[15496]])),
        ("one sequence", torch.tensor([[15496, 11, 616, 318]])),
        (
            "two sequences",
            torch.tensor(
                [
                    [15496, 11, 616, 318],
                    [464, 995, 318, 257],
                ]
            ),
        ),
    ]


def compare_logits(
    case_name: str,
    input_ids: torch.Tensor,
    custom_model: GPT2,
    reference_model: GPT2LMHeadModel,
) -> None:
    """Compare shape, numeric values, and next-token predictions for one input."""
    with torch.inference_mode():
        custom_logits = custom_model(input_ids)
        reference_logits = reference_model(input_ids).logits

    if custom_logits.shape != reference_logits.shape:
        raise AssertionError(
            f"{case_name}: logit shapes differ: "
            f"{tuple(custom_logits.shape)} vs {tuple(reference_logits.shape)}"
        )

    absolute_difference = (custom_logits - reference_logits).abs()
    maximum_absolute_error = absolute_difference.max().item()
    mean_absolute_error = absolute_difference.mean().item()

    # Relative L1 error compares mean error to the typical reference-logit size.
    reference_scale = reference_logits.abs().mean().item()
    relative_l1_error = mean_absolute_error / max(
        reference_scale,
        torch.finfo(reference_logits.dtype).eps,
    )

    predictions_match = torch.equal(
        custom_logits.argmax(dim=-1),
        reference_logits.argmax(dim=-1),
    )

    print(
        f"{case_name}: shape={tuple(custom_logits.shape)}, "
        f"max_abs_error={maximum_absolute_error:.8g}, "
        f"mean_abs_error={mean_absolute_error:.8g}, "
        f"relative_l1_error={relative_l1_error:.8g}, "
        f"argmax_match={predictions_match}"
    )

    # These CPU float32 tolerances are based on the observed maximum error
    # (about 1.45e-4) for a two-sequence input with this checkpoint.
    torch.testing.assert_close(
        custom_logits,
        reference_logits,
        atol=ABSOLUTE_TOLERANCE,
        rtol=RELATIVE_TOLERANCE,
    )
    if not predictions_match:
        raise AssertionError(f"{case_name}: next-token predictions differ.")


def check_causal_prefix_behavior(custom_model: GPT2) -> None:
    """Confirm a changed future token cannot alter earlier token predictions."""
    original_input = torch.tensor([[15496, 11, 616, 318]])
    changed_future_input = original_input.clone()
    changed_future_input[0, -1] = 257

    with torch.inference_mode():
        original_logits = custom_model(original_input)
        changed_logits = custom_model(changed_future_input)

    # The final token changes, but every earlier position can only attend left.
    torch.testing.assert_close(
        original_logits[:, :-1, :],
        changed_logits[:, :-1, :],
        atol=ABSOLUTE_TOLERANCE,
        rtol=RELATIVE_TOLERANCE,
    )
    print(
        "Causal prefix check passed: changing the final input token "
        "did not change earlier logits."
    )


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint_dir / "model.safetensors"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Download GPT-2 Small with scripts/download_checkpoint.py first."
        )

    # CPU float32 keeps this comparison repeatable and avoids device-specific
    # numerical differences while validating the model architecture.
    custom_model = GPT2(GPT2Config())
    loading_report = load_gpt2_checkpoint(custom_model, str(checkpoint_path))
    reference_model = GPT2LMHeadModel.from_pretrained(
        args.checkpoint_dir,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
    )

    custom_model.eval()
    reference_model.eval()
    print(loading_report)

    for case_name, input_ids in build_test_inputs():
        compare_logits(
            case_name,
            input_ids,
            custom_model,
            reference_model,
        )

    check_causal_prefix_behavior(custom_model)
    print("All custom-model logits match the Hugging Face reference.")


if __name__ == "__main__":
    main()
