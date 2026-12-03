import torch

from gpt2_core.utils.device import get_device


def test_device_is_valid():
    device = get_device()

    assert isinstance(device, torch.device)


def test_device_is_supported():
    device = get_device()

    assert device.type in ("cuda", "mps", "cpu")


def test_device_prefers_cuda_when_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert get_device() == torch.device("cuda")


def test_device_uses_mps_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert get_device() == torch.device("mps")


def test_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    assert get_device() == torch.device("cpu")
