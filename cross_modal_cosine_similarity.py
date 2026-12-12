"""Small reusable operations for video anomaly detection."""
from __future__ import annotations


import torch
import torch.nn.functional as F


def cross_modal_cosine_similarity(
    Xf: torch.Tensor,
    Xtext: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute frame-to-category cosine similarity.

    Args:
        Xf: Visual features of shape [N, T, D].
        Xtext: Text features of shape [C, D] (C includes normal class).
        eps: Small value for stable L2 normalization.

    Returns:
        Similarity scores of shape [N, T, C], in [-1, 1].
    """
    if Xf.ndim != 3:
        raise ValueError(f"Xf must have shape [N, T, D], got {tuple(Xf.shape)}")
    if Xtext.ndim != 2:
        raise ValueError(f"Xtext must have shape [C, D], got {tuple(Xtext.shape)}")
    if Xtext.shape[-1] == 2 * Xf.shape[-1]:
        Xf = torch.cat((Xf, Xf), dim=-1)  # explicit dimension reconciliation
    if Xf.shape[-1] != Xtext.shape[-1]:
        raise ValueError("Xf and Xtext must have the same feature dimension D")
    if Xf.device != Xtext.device:
        raise ValueError("Xf and Xtext must be on the same device")
    if not Xf.is_floating_point() or not Xtext.is_floating_point():
        raise TypeError("Xf and Xtext must be floating-point tensors")

    visual = F.normalize(Xf, p=2, dim=-1, eps=eps)
    textual = F.normalize(Xtext, p=2, dim=-1, eps=eps)
    return visual @ textual.transpose(0, 1)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    Xf = torch.randn(1, 10, 512, device=device)
    Xtext = torch.randn(14, 512, device=device)
    q_l = cross_modal_cosine_similarity(Xf, Xtext)
    print("Device:", device)
    print("Xf:", tuple(Xf.shape))
    print("Xtext:", tuple(Xtext.shape))
    print("q_l:", tuple(q_l.shape))
    assert q_l.shape == (1, 10, 14)
    assert torch.isfinite(q_l).all()
    assert torch.all(q_l.abs() <= 1.00001)
    Xf.requires_grad_(True)
    cross_modal_cosine_similarity(Xf, Xtext).sum().backward()
    assert Xf.grad is not None
    print("Backward pass: OK")


if __name__ == "__main__":
    main()
