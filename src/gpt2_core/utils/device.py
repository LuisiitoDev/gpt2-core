import torch

def get_device() -> torch.device:
    """Prefer CUDA, then Apple MPS, and fall back to CPU."""
    device_type = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    return torch.device(device_type)