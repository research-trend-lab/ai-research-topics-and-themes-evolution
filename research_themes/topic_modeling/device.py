"""Cross-platform compute device selection for the embedding model.

"auto" picks the best available accelerator on any OS:
    NVIDIA GPU (Linux/Windows)  -> cuda
    Apple Silicon (macOS)       -> mps
    anything else               -> cpu

An explicitly requested device that is not available falls back to auto with
a warning instead of crashing, so the same config file runs everywhere.
"""

import torch


def resolve_device(requested="auto"):
    requested = (requested or "auto").lower()

    def auto():
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if requested == "auto":
        device = auto()
    elif requested == "cuda" and not torch.cuda.is_available():
        device = auto()
        print(f"WARNING: cuda requested but not available; using {device}.")
    elif requested == "mps" and not (
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    ):
        device = auto()
        print(f"WARNING: mps requested but not available; using {device}.")
    else:
        device = requested

    print(f"Embedding device: {device}")
    return device
