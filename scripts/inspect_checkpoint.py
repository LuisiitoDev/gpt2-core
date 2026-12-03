
from safetensors import safe_open

checkpoint_path = "checkpoints/gpt2-small/model.safetensors"

with safe_open(checkpoint_path, framework="pt", device="cpu") as checkpoint:
    keys = checkpoint.keys()

    block_indexes = sorted({
        int(key.split(".")[1])
        for key in keys
        if key.startswith("h.")
    })

    print("Transformer blocks:", block_indexes)
    print("Total blocks:", len(block_indexes))

    print("\nFirst block parameters:")
    for key in keys:
        if key.startswith("h.0."):
            print(key, checkpoint.get_tensor(key).shape)
