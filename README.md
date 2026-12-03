# gpt2-core

An educational, from-scratch GPT-2 Small implementation in PyTorch. The project
focuses on understanding how the model turns text into token predictions, and
can load the original pretrained GPT-2 Small weights for inference.

## How GPT-2 turns text into a prediction

The tokenizer first turns text into integer IDs. The model then combines a
learned representation of each token with a learned representation of its
position. Transformer blocks update those representations, and a final linear
layer produces one vocabulary score for every input position.

```mermaid
flowchart LR
    A["Prompt text"] --> B["GPT-2 tokenizer"]
    B --> C["Token IDs: [batch, sequence]"]
    C --> D["Token + position embeddings"]
    D --> E["12 transformer blocks"]
    E --> F["Final LayerNorm"]
    F --> G["Language-model head"]
    G --> H["Logits: [batch, sequence, vocabulary]"]
    H --> I["Choose next token"]
    I --> J["Append token and repeat"]
    J --> C
```

For GPT-2 Small, the main tensor shapes are:

| Stage | Shape | Meaning |
| --- | --- | --- |
| Input IDs | `[batch, sequence]` | One integer token ID per prompt position |
| Embeddings | `[batch, sequence, 768]` | A 768-number representation at each position |
| Attention heads | `[batch, 12, sequence, 64]` | 12 heads, each working with 64 features |
| Attention scores | `[batch, 12, sequence, sequence]` | How much each position attends to earlier positions |
| MLP hidden layer | `[batch, sequence, 3072]` | Per-token feature expansion inside each block |
| Output logits | `[batch, sequence, 50257]` | One score for every GPT-2 vocabulary token |

### Causal self-attention

Attention lets each token gather useful information from earlier tokens. For
queries `Q`, keys `K`, and values `V`, GPT-2 uses:

```text
Attention(Q, K, V) = softmax((Q x K^T) / sqrt(head_dim)) x V
```

Queries and keys determine which earlier positions are relevant; values carry
the information that is combined. Dividing by `sqrt(head_dim)` keeps scores at
a useful scale before softmax. A causal mask hides future positions, so changing
a later token cannot affect the predictions at earlier positions.

Each transformer block also has a feed-forward network that expands each
position from 768 to 3072 features, applies GPT-2's tanh-approximated
`gelu_new` activation, and projects back to 768.

## Source layout

The installable Python package lives under `src/gpt2_core`:

- `config` - GPT-2 Small dimensions and settings
- `tokenizer` - wrapper around the pretrained GPT-2 tokenizer
- `models` - embeddings, causal attention, feed-forward network, transformer
  block, and complete GPT-2 model
- `generation` - greedy and sampling-based autoregressive generation
- `utils` - device selection and strict pretrained-checkpoint loading
- `cli.py` - command-line generation interface

Tests, scripts, experiments, downloaded checkpoints, and data stay outside the
Python package.

## Setup

The project targets Python 3.11 and uses `uv` to manage dependencies:

```bash
uv python install 3.11
uv sync --python 3.11
```

## Download GPT-2 Small

The download script saves the pretrained weights and only the tokenizer/config
files needed by this project:

```bash
uv run python scripts/download_checkpoint.py
```

The default location is `checkpoints/gpt2-small/`. The large `model.safetensors`
file is downloaded from `openai-community/gpt2`.

## Generate text

Start an interactive chat from the project directory:

```bash
uv run gpt2-core
```

Enter prompts at the `You:` prompt. GPT-2 continues each one without reloading
the model. Type `exit` to end the chat. The model configuration, tokenizer,
architecture, and checkpoint are initialized before the first prompt; during
the chat, each request only tokenizes its new prompt and runs inference using
that same model instance.

You can also send one prompt and exit immediately:

```bash
uv run gpt2-core --prompt "The meaning of life is"
```

Greedy decoding is the default: at each step, the model chooses the token with
the highest score.

```bash
uv run python scripts/generate.py --prompt "The meaning of life is"
```

The default device selection prefers CUDA, then Apple MPS, and then CPU. Select
a device explicitly with `--device cpu`, `--device mps`, or `--device cuda`.
An explicitly requested accelerator must be available.

For more varied text, enable sampling. Temperature adjusts how concentrated the
probabilities are; top-k limits the choices to the K highest-scoring tokens; and
top-p keeps the smallest high-probability set whose cumulative probability
reaches P. These options only affect generation when `--sample` is present:

```bash
uv run python scripts/generate.py \
  --prompt "The meaning of life is" \
  --sample \
  --temperature 0.8 \
  --top-k 40 \
  --top-p 0.95 \
  --max-new-tokens 80
```

The prompt and requested new tokens must fit within GPT-2 Small's 1024-token
context window. Generation stops early if GPT-2 predicts its end-of-text token.

For sampling, the model converts each vocabulary score `logit_i` into a
probability using:

```text
p(token_i) = softmax(logit_i / temperature)
```

The temperature divides each score before softmax. A value below 1 makes
high-scoring choices more likely; a value above 1 spreads probability more
evenly. Greedy decoding skips sampling and directly chooses the highest score.

## Validate against Hugging Face

The validation script loads the same local weights into this implementation and
Hugging Face Transformers, then checks output shapes, numerical agreement, and
next-token predictions:

```bash
uv run python scripts/validate_against_hf.py
```

It also changes a future input token and confirms that earlier logits remain
unchanged. The comparison uses CPU float32 with `atol=2e-4` and `rtol=1e-4`.

## Tests

Run the complete test suite with:

```bash
uv run pytest
```

Most tests use small configurations and synthetic inputs. The real-checkpoint
integration test is skipped when `checkpoints/gpt2-small/model.safetensors` is
not present.

## Scope and implementation notes

- The model architecture is implemented locally; pretrained tensors are loaded
  from the original GPT-2 Small checkpoint.
- The checkpoint loader validates expected keys, tensor shapes, and causal-mask
  contents before using the weights. GPT-2's token embedding and language-model
  head share the same weight matrix.
- The implementation supports inference and text generation, not training or
  fine-tuning.
- Generation recomputes the model over the current sequence at every step. It
  does not use a key/value cache, which keeps the data flow simple but is slower
  for long outputs than optimized inference engines.
