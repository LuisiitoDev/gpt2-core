import argparse
import logging
from pathlib import Path

import torch

from gpt2_core.config.model_config import GPT2Config
from gpt2_core.generation import generate_text
from gpt2_core.models.gpt2 import GPT2
from gpt2_core.tokenizer.gpt2_tokenizer import GPT2TokenizerWrapper
from gpt2_core.utils.checkpoint import load_gpt2_checkpoint
from gpt2_core.utils.device import get_device

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)


def create_parser() -> argparse.ArgumentParser:
    """Create the command-line options shared by the module and console entrypoint."""
    parser = argparse.ArgumentParser(
        description="Generate text with this repository's GPT-2 Small model."
    )
    parser.add_argument(
        "--prompt",
        help="Generate one continuation and exit; omit to start an interactive chat.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "gpt2-small",
        help="Directory containing GPT-2 weights and tokenizer files.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=50,
        help="Maximum number of tokens to generate after the prompt.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
        help="Compute device; auto prefers CUDA, then Apple MPS, then CPU.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Sample tokens instead of choosing the highest-scoring token.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling randomness scale; used only with --sample.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help="Limit sampling to the top K tokens; used only with --sample.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        help="Use nucleus sampling with this probability mass; used only with --sample.",
    )
    return parser


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    """Read prompt, checkpoint, decoding, and device options from the command line."""
    return create_parser().parse_args(arguments)


def _select_device(device_name: str, parser: argparse.ArgumentParser) -> torch.device:
    """Choose an available requested device or report why it cannot be used."""
    if device_name == "auto":
        return get_device()

    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested, but it is not available.")

    if (
        device_name == "mps"
        and not torch.backends.mps.is_available()
    ):
        parser.error("Apple MPS was requested, but it is not available.")

    return torch.device(device_name)


def _generate_prompt(
    model: GPT2,
    tokenizer: GPT2TokenizerWrapper,
    prompt: str,
    args: argparse.Namespace,
    request_number: int,
) -> str:
    """Run one generation request using the already-loaded model and tokenizer."""
    LOGGER.info("Generation request %d started.", request_number)
    generated_text = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        do_sample=args.sample,
    )
    LOGGER.info("Generation request %d completed.", request_number)
    return generated_text


def main(arguments: list[str] | None = None) -> None:
    """Load GPT-2 once, then handle one prompt or an interactive chat session."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = create_parser()
    args = parser.parse_args(arguments)
    device = _select_device(args.device, parser)
    checkpoint_path = args.checkpoint_dir / "model.safetensors"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Run scripts/download_checkpoint.py first."
        )

    LOGGER.info("Initializing GPT-2 configuration and tokenizer.")
    config = GPT2Config()
    tokenizer = GPT2TokenizerWrapper(str(args.checkpoint_dir))

    LOGGER.info("Building the GPT-2 model architecture.")
    model = GPT2(config)

    LOGGER.info("Loading pretrained checkpoint from %s.", checkpoint_path)
    loading_report = load_gpt2_checkpoint(model, str(checkpoint_path))
    model.to(device)
    model.eval()

    LOGGER.info("Checkpoint loaded: %s", loading_report)
    LOGGER.info(
        "GPT-2 is ready on %s (%d layers, %d heads, %d embedding dimensions).",
        device,
        config.num_layers,
        config.num_heads,
        config.embedding_dim,
    )

    if args.prompt is not None:
        # Keep the original one-shot mode available for shell scripts.
        generated_text = _generate_prompt(
            model,
            tokenizer,
            args.prompt,
            args,
            request_number=1,
        )
        print(generated_text)
        return

    LOGGER.info("Interactive chat started. Type 'exit' to quit.")
    request_number = 0
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            LOGGER.info("Interactive chat ended.")
            return

        if prompt.lower() == "exit":
            LOGGER.info("Exit command received; ending interactive chat.")
            return
        if not prompt:
            LOGGER.warning("Enter a prompt, or type 'exit' to quit.")
            continue

        request_number += 1
        try:
            generated_text = _generate_prompt(
                model,
                tokenizer,
                prompt,
                args,
                request_number,
            )
        except (TypeError, ValueError) as error:
            LOGGER.error("Generation request %d failed: %s", request_number, error)
            continue

        print(f"GPT-2: {generated_text}")
