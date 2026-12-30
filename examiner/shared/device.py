"""Which processor the models run on: ALETHES_DEVICE if it is set, else an Nvidia card, an Apple one, or the plain processor."""
import functools
import os


@functools.lru_cache(1)
def name():
    import torch
    return os.environ.get("ALETHES_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def finish():
    """Waits for the graphics processor and gives back what it no longer needs: its allocator keeps whatever was once used"""
    import torch
    own = {"cuda": torch.cuda, "mps": torch.mps}.get(name().split(":")[0])
    if own:
        own.synchronize()
        own.empty_cache()
