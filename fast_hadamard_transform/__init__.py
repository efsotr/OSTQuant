"""Minimal Hadamard transform utilities used by OSTQuant.

The original implementation relied on the third-party
``fast-hadamard-transform`` package, but that dependency complicates
installation because it has to be built against an existing PyTorch
binary.  The helper below implements the subset of functionality we
need using stock PyTorch ops so the project can depend on a much
smaller set of external packages.
"""
from __future__ import annotations

from typing import Optional

import torch


def hadamard_transform(input: torch.Tensor, scale: Optional[torch.Tensor | float] = None) -> torch.Tensor:
    """Apply an in-place Fast Walsh-Hadamard Transform along the last dim."""
    if not isinstance(input, torch.Tensor):
        raise TypeError("`input` must be a torch.Tensor")
    n = input.shape[-1]
    if n == 0 or n & (n - 1):
        raise ValueError("The last dimension must be a power of two for the Hadamard transform.")
    x = input.contiguous().view(-1, n)
    h = 1
    while h < n:
        x = x.view(-1, n // (2 * h), 2, h)
        a = x[:, :, 0, :].clone()
        b = x[:, :, 1, :]
        x[:, :, 0, :] = a + b
        x[:, :, 1, :] = a - b
        x = x.view(-1, n)
        h *= 2
    result = x.view_as(input)
    if scale is not None:
        result = result * scale
    return result

__all__ = ["hadamard_transform"]
