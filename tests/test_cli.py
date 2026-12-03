import logging
from types import SimpleNamespace

import torch
from torch import nn

from gpt2_core import cli
from gpt2_core.cli import parse_args


def test_cli_defaults_to_interactive_greedy_generation_and_auto_device():
    args = parse_args([])

    assert args.prompt is None
    assert args.max_new_tokens == 50
    assert args.device == "auto"
    assert args.sample is False
    assert args.temperature == 1.0
    assert args.top_k is None
    assert args.top_p is None


def test_cli_reads_sampling_options():
    args = parse_args(
        [
            "--prompt",
            "A small prompt",
            "--sample",
            "--temperature",
            "0.8",
            "--top-k",
            "40",
            "--top-p",
            "0.95",
            "--max-new-tokens",
            "25",
            "--device",
            "cpu",
        ]
    )

    assert args.sample is True
    assert args.temperature == 0.8
    assert args.top_k == 40
    assert args.top_p == 0.95
    assert args.max_new_tokens == 25
    assert args.device == "cpu"


def test_interactive_chat_loads_once_and_reuses_model_for_each_prompt(
    monkeypatch,
    tmp_path,
    caplog,
    capsys,
):
    checkpoint_dir = tmp_path / "checkpoints" / "gpt2-small"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "model.safetensors").touch()

    config = SimpleNamespace(
        num_layers=12,
        num_heads=12,
        embedding_dim=768,
    )
    model_instances = []
    tokenizer_instances = []
    checkpoint_loads = []
    generation_requests = []

    class FakeModel(nn.Module):
        def __init__(self, model_config):
            super().__init__()
            assert model_config is config
            self.parameter = nn.Parameter(torch.zeros(()))
            self.eval_calls = 0
            model_instances.append(self)

        def eval(self):
            self.eval_calls += 1
            return super().eval()

    class FakeTokenizer:
        def __init__(self, model_path):
            assert model_path == str(checkpoint_dir)
            tokenizer_instances.append(self)

    def fake_load_checkpoint(model, checkpoint_path):
        checkpoint_loads.append((model, checkpoint_path))
        return "fake checkpoint report"

    def fake_generate_text(**kwargs):
        generation_requests.append(kwargs)
        return f"continuation for {kwargs['prompt']}"

    prompts = iter(["first prompt", "second prompt", "exit"])
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "GPT2Config", lambda: config)
    monkeypatch.setattr(cli, "GPT2", FakeModel)
    monkeypatch.setattr(cli, "GPT2TokenizerWrapper", FakeTokenizer)
    monkeypatch.setattr(cli, "load_gpt2_checkpoint", fake_load_checkpoint)
    monkeypatch.setattr(cli, "generate_text", fake_generate_text)
    monkeypatch.setattr(cli, "_select_device", lambda *_: torch.device("cpu"))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(prompts))

    with caplog.at_level(logging.INFO):
        cli.main([])

    model = model_instances[0]
    assert len(model_instances) == 1
    assert len(tokenizer_instances) == 1
    assert checkpoint_loads == [
        (model, str(checkpoint_dir / "model.safetensors"))
    ]
    assert model.eval_calls == 1
    assert [request["prompt"] for request in generation_requests] == [
        "first prompt",
        "second prompt",
    ]
    assert all(request["model"] is model for request in generation_requests)
    assert all(
        request["tokenizer"] is tokenizer_instances[0]
        for request in generation_requests
    )

    output = capsys.readouterr().out
    assert "GPT-2: continuation for first prompt" in output
    assert "GPT-2: continuation for second prompt" in output
    assert "Loading pretrained checkpoint" in caplog.text
    assert "Generation request 1 started." in caplog.text
    assert "Generation request 2 started." in caplog.text
    assert "Exit command received" in caplog.text
