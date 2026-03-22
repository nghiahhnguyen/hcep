"""Reconstruction quality metrics for sparse coding."""

import torch


def reconstruction_error(signal: torch.Tensor, dictionary: torch.Tensor, sparse_code: torch.Tensor) -> float:
    """L2 norm of the residual: ||signal - dictionary @ sparse_code||."""
    reconstructed = dictionary @ sparse_code
    return torch.norm(signal - reconstructed).item()


def cosine_similarity(signal: torch.Tensor, dictionary: torch.Tensor, sparse_code: torch.Tensor) -> float:
    """Cosine similarity between original and reconstructed signal."""
    reconstructed = dictionary @ sparse_code
    return torch.nn.functional.cosine_similarity(
        signal.unsqueeze(0), reconstructed.unsqueeze(0)
    ).item()


def sparsity(sparse_code: torch.Tensor) -> int:
    """Number of nonzero entries in the sparse code."""
    return (sparse_code.abs() > 1e-10).sum().item()
