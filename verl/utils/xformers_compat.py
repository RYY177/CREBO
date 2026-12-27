"""Opt-in, process-local attention compatibility for rollout workers."""

import logging
import os


def configure_xformers_runtime() -> bool:
    """Disable xFormers FA3 only when requested by this worker's environment.

    Call after the GPU worker has selected its CUDA device, before constructing
    its in-process vLLM engine. Importing xformers.ops can initialize CUDA, so
    this must not run as an eager Ray worker-process setup hook.
    """
    if os.environ.get("VERL_XFORMERS_DISABLE_FA3", "0") != "1":
        return False

    import torch

    if not torch.cuda.is_initialized():
        raise RuntimeError("Configure xFormers only after the GPU worker initializes CUDA")

    from xformers.ops.fmha import dispatch

    setter = getattr(dispatch, "_set_use_fa3", None)
    getter = getattr(dispatch, "_get_use_fa3", None)
    if not callable(setter) or not callable(getter):
        raise RuntimeError("Installed xFormers does not expose the requested FA3 dispatch switch")
    setter(False)
    if getter():
        raise RuntimeError("Failed to disable xFormers FA3 dispatch")
    logging.getLogger(__name__).warning(
        "[attention-compat] pid=%s cuda_device=%s xformers_fa3=False; "
        "other supported xFormers kernels remain available",
        os.getpid(),
        torch.cuda.current_device(),
    )
    return True
