import math

import torch

from gpt2_core.models.gpt2 import GPT2
from gpt2_core.tokenizer.gpt2_tokenizer import GPT2TokenizerWrapper


def _apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Keep only the ``top_k`` highest-scoring vocabulary tokens."""
    number_to_keep = min(top_k, logits.size(-1))
    top_indices = torch.topk(logits, k=number_to_keep, dim=-1).indices

    # Sampling from the remaining -inf logits is impossible after softmax.
    keep_mask = torch.zeros_like(logits, dtype=torch.bool)
    keep_mask.scatter_(dim=-1, index=top_indices, value=True)
    return logits.masked_fill(~keep_mask, float("-inf"))


def _apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Keep the smallest high-probability token set whose mass reaches ``top_p``."""
    if top_p == 1.0:
        return logits

    # Nucleus sampling needs probabilities in descending order so their
    # cumulative sum tells us how much probability mass is retained.
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
    cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)

    # Keep the token that crosses the threshold; remove only tokens after it.
    sorted_tokens_to_remove = cumulative_probabilities > top_p
    sorted_tokens_to_remove[..., 1:] = sorted_tokens_to_remove[..., :-1].clone()
    sorted_tokens_to_remove[..., 0] = False

    # Convert the removal mask back to the original vocabulary order.
    tokens_to_remove = torch.zeros_like(sorted_tokens_to_remove).scatter(
        dim=-1,
        index=sorted_indices,
        src=sorted_tokens_to_remove,
    )
    return logits.masked_fill(tokens_to_remove, float("-inf"))


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
) -> torch.Tensor:
    """Turn next-token scores into a sampleable distribution and draw one token."""
    # p(token i) = softmax(logit_i / temperature). Lower temperatures sharpen
    # probabilities; higher temperatures make them more uniform.
    sampling_logits = logits / temperature

    if top_k is not None:
        sampling_logits = _apply_top_k(sampling_logits, top_k)

    if top_p is not None:
        sampling_logits = _apply_top_p(sampling_logits, top_p)

    probabilities = torch.softmax(sampling_logits, dim=-1)
    return torch.multinomial(probabilities, num_samples=1)


def generate_text(
    model: GPT2,
    tokenizer: GPT2TokenizerWrapper,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    do_sample: bool = False,
    eos_token_id: int | None = None,
) -> str:
    """Generate text by repeatedly asking our GPT-2 model for the next token.

    Args:
        model: Our custom GPT-2 model in evaluation mode, optionally moved to
            CPU, MPS, or CUDA.
        tokenizer: GPT-2 tokenizer used to convert between text and token IDs.
        prompt: Text that starts the generated sequence.
        max_new_tokens: Maximum number of tokens to add after the prompt.
        temperature: Positive sampling scale; lower values favor high scores.
        top_k: If sampling, retain at most this many highest-scoring tokens.
        top_p: If sampling, retain the smallest set reaching this probability mass.
        do_sample: Sample from probabilities; otherwise always choose the top score.
        eos_token_id: Token that ends generation; defaults to the tokenizer's EOS.

    Returns:
        The prompt followed by generated text, with special tokens omitted.

        Generation uses input IDs shaped ``[1, sequence_length]``. The model
        returns logits shaped ``[1, sequence_length, vocabulary_size]``, and
        each decoding step appends one selected token ID.

    Raises:
        ValueError: If generation options are invalid, the prompt is empty, or
            the requested sequence would exceed the model's context window.
        TypeError: If an option has the wrong type.
    """
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
        raise TypeError("max_new_tokens must be an integer.")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
        raise TypeError("temperature must be a number.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a positive finite number.")
    if not isinstance(do_sample, bool):
        raise TypeError("do_sample must be a boolean.")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
    if top_p is not None:
        if not isinstance(top_p, (int, float)) or isinstance(top_p, bool):
            raise TypeError("top_p must be a number.")
        if not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p must be greater than 0 and at most 1.")

    prompt_token_ids = tokenizer.encode(prompt)
    if not prompt_token_ids:
        raise ValueError("The prompt must encode to at least one token.")

    context_length = model.config.context_length
    if len(prompt_token_ids) + max_new_tokens > context_length:
        raise ValueError(
            "Prompt plus max_new_tokens exceeds the model's context length."
        )

    vocabulary_size = model.config.vocab_size
    if eos_token_id is None:
        eos_token_id = tokenizer.tokenizer.eos_token_id
    if eos_token_id is not None:
        if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int):
            raise TypeError("eos_token_id must be an integer.")
        if not 0 <= eos_token_id < vocabulary_size:
            raise ValueError("eos_token_id must be a valid token ID.")

    # Put prompt IDs beside the model's parameters so embeddings and inputs
    # are on the same device (CPU, MPS, or CUDA).
    model_device = next(model.parameters()).device
    input_ids = torch.tensor(
        [prompt_token_ids],
        dtype=torch.long,
        device=model_device,
    )

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            # The model returns [batch, sequence, vocabulary] logits.
            logits = model(input_ids)

            # Only the last position predicts the token that comes next.
            next_token_logits = logits[:, -1, :]

            if do_sample:
                next_token = _sample_next_token(
                    next_token_logits,
                    float(temperature),
                    top_k,
                    float(top_p) if top_p is not None else None,
                )
            else:
                # Greedy decoding chooses the vocabulary ID with the largest score.
                next_token = torch.argmax(
                    next_token_logits,
                    dim=-1,
                    keepdim=True,
                )

            # Append the prediction so the next loop can condition on it.
            input_ids = torch.cat((input_ids, next_token), dim=1)

            if eos_token_id is not None and next_token.item() == eos_token_id:
                break

    return tokenizer.decode(
        input_ids[0].tolist(),
        skip_special_tokens=True,
    )