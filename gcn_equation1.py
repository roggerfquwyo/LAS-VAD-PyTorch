"""Global GCN based on Equation (1) of LAS-VAD (Wang & Zhao, CVPR 2026), with residual.

Paper (Eq. 1):
    A  = cosine_similarity(Xh, Xh)
    Xf = GELU(Softmax(A) @ Xh @ W)

This implementation adds an identity residual connection, as used by other
GCN-based weakly supervised VAD papers (not shown by the LAS-VAD authors):
    Xf = GELU(Softmax(A) @ Xh @ W + Xh)

    Xh --> GCN --> (+) --> GELU --> Xf
     |              ^
     +--------------+
       identity connection

No trainable parameters are added (W is the only one). Defaults:
use_residual=True, similarity_threshold=None (plain cosine adjacency, as in
the paper). Set use_residual=False to recover the paper's literal Eq. 1.
The printed X_l in Eq. 1 is interpreted as X_h.
Checkpoints record use_residual; loading one trained with a different setting
raises an error, because the two architectures are not interchangeable.
"""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class GlobalGCN(nn.Module):
    def __init__(self, N: int = 1, T: int = 10, D: int = 512,
                 device: str | torch.device = "cpu",
                 use_residual: bool = True,
                 similarity_threshold: float | None = None) -> None:
        super().__init__()
        if min(N, T, D) < 1:
            raise ValueError("N, T and D must be positive")
        self.N, self.T, self.D = N, T, D
        self.device = torch.device(device)
        self.use_residual = use_residual
        self.similarity_threshold = similarity_threshold
        self.W = nn.Parameter(torch.empty(D, D))
        self.init_parameters()
        self.set_device(device)

    def init_parameters(self) -> None:
        """Xavier-uniform initialization of the learnable graph projection."""
        nn.init.xavier_uniform_(self.W)

    def set_device(self, device: str | torch.device):
        self.to(device)
        self.device = torch.device(device)
        return self

    def train(self, mode: bool = True):
        return super().train(mode)

    def eval(self):
        return self.train(False)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        if path.suffix != ".pt":
            raise ValueError("Checkpoint must end with .pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict(),
                    "config": {"N": self.N, "T": self.T, "D": self.D,
                               "use_residual": self.use_residual,
                               "similarity_threshold": self.similarity_threshold}}, path)

    def load(self, path: str | Path):
        checkpoint = torch.load(path, map_location=self.W.device, weights_only=True)
        config = checkpoint.get("config", {})
        if config.get("D", self.D) != self.D:
            raise ValueError("Checkpoint feature dimension D does not match")
        # The residual changes the function computed by W, so a mismatch must
        # not load silently. Old checkpoints without the field were trained
        # without a residual.
        saved_residual = config.get("use_residual", False)
        if saved_residual != self.use_residual:
            raise ValueError(
                f"Checkpoint was trained with use_residual={saved_residual} but the "
                f"model uses use_residual={self.use_residual}; retrain or construct "
                f"GlobalGCN(use_residual={saved_residual}).")
        self.load_state_dict(checkpoint["state_dict"])
        return self

    def forward(self, Xh: torch.Tensor) -> torch.Tensor:
        if Xh.ndim != 3 or Xh.shape[-1] != self.D:
            raise ValueError(f"Expected [batch, time, {self.D}], got {tuple(Xh.shape)}")
        if Xh.device != self.W.device:
            raise ValueError(f"Input on {Xh.device}, weights on {self.W.device}")
        # N and T are expected sizes; actual batch/time sizes may vary.
        # Normalize each temporal feature to calculate pairwise cosine similarity.
        normalized = F.normalize(Xh, p=2, dim=-1, eps=1e-8)
        A = normalized @ normalized.transpose(-1, -2)  # [B,T,T]
        if self.similarity_threshold is not None:
            A = F.threshold(A, self.similarity_threshold, 0.0)
        adjacency = torch.softmax(A, dim=-1)           # rows sum to 1
        Xg = (adjacency @ Xh) @ self.W                 # [B,T,D]
        if self.use_residual:
            Xg = Xg + Xh
        Xf = F.gelu(Xg)
        return Xf


def main() -> None:
    from local_temporal_transformer import LocalTemporalTransformer

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    local = LocalTemporalTransformer(
        clip_dim=512, window_size=4, stride=2, N=1, device=device
    )
    gcn = GlobalGCN(N=1, T=10, D=512, device=device)
    x = torch.randn(1, 10, 512, device=device)

    local.eval()
    gcn.eval()
    with torch.inference_mode():
        Xh = local(x)
        Xf = gcn(Xh)
    print("Device:", device)
    print("X:", tuple(x.shape))
    print("Xh:", tuple(Xh.shape))
    print("Xf:", tuple(Xf.shape))
    assert Xf.shape == (1, 10, 512)
    assert torch.isfinite(Xf).all()

    checkpoint = Path("gcn_equation1_test.pt")
    gcn.save(checkpoint)
    restored = GlobalGCN(N=1, T=10, D=512, device=device).load(checkpoint).eval()
    with torch.inference_mode():
        Xf_restored = restored(Xh)
    assert torch.allclose(Xf, Xf_restored, atol=1e-6)
    print("Checkpoint save/load: OK")
    checkpoint.unlink()

    local.train()
    gcn.train()
    local.zero_grad(set_to_none=True)
    gcn.zero_grad(set_to_none=True)
    loss = gcn(local(x)).square().mean()
    loss.backward()
    assert gcn.W.grad is not None and torch.isfinite(gcn.W.grad).all()
    assert local.position_embedding.grad is not None
    print("End-to-end backward pass: OK")


if __name__ == "__main__":
    main()
