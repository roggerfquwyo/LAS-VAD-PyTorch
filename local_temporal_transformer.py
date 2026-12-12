"""Local temporal self-attention for CLIP video features.

Input/output: [batch, sequence_length, clip_dim].
Overlapping window predictions are averaged at each temporal position.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class LocalTemporalTransformer(nn.Module):
    def __init__(
        self,
        clip_dim: int = 512,
        window_size: int = 4,
        stride: int = 2,
        N: int = 1,
        device: str = "cpu",
        num_heads: int = 8,
        num_layers: int = 1,
        ff_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if clip_dim <= 0 or window_size <= 0 or stride <= 0 or N <= 0:
            raise ValueError("clip_dim, window_size, stride and N must be positive")
        if stride > window_size:
            raise ValueError("stride must be <= window_size to cover all tokens")
        if clip_dim % num_heads != 0:
            raise ValueError("clip_dim must be divisible by num_heads")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.clip_dim = clip_dim
        self.window_size = window_size
        self.stride = stride
        self.N = N  # Expected batch size; actual forward batch size may vary.
        self.device = torch.device(device)
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.ff_dim = ff_dim if ff_dim is not None else 4 * clip_dim
        self.dropout = dropout

        # Learned position information is shared across all windows.
        self.position_embedding = nn.Parameter(torch.empty(1, window_size, clip_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=clip_dim,
            nhead=num_heads,
            dim_feedforward=self.ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.init_parameters()
        self.set_device(device)

    def init_parameters(self) -> None:
        """Reinitialize weights. Call before training, not after loading weights."""
        with torch.no_grad():
            nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
            for module in self.modules():
                if isinstance(module, nn.MultiheadAttention):
                    if module.in_proj_weight is not None:
                        nn.init.xavier_uniform_(module.in_proj_weight)
                    if module.in_proj_bias is not None:
                        nn.init.zeros_(module.in_proj_bias)
                    if module.bias_k is not None:
                        nn.init.zeros_(module.bias_k)
                    if module.bias_v is not None:
                        nn.init.zeros_(module.bias_v)
                elif isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LayerNorm):
                    if module.elementwise_affine:
                        nn.init.ones_(module.weight)
                        if module.bias is not None:
                            nn.init.zeros_(module.bias)

    def set_device(self, device: str | torch.device):
        target = torch.device(device)
        self.to(target)
        self.device = target
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        return self

    def eval(self):
        return self.train(False)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        if path.suffix != ".pt":
            raise ValueError("Checkpoint filename must end in .pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "clip_dim": self.clip_dim,
                "window_size": self.window_size,
                "stride": self.stride,
                "N": self.N,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
                "ff_dim": self.ff_dim,
                "dropout": self.dropout,
            },
        }, path)

    def load(self, path: str | Path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if "config" in checkpoint:
            cfg = checkpoint["config"]
            for key in ("clip_dim", "window_size", "num_heads", "num_layers", "ff_dim"):
                if cfg[key] != getattr(self, key):
                    raise ValueError(f"Checkpoint {key}={cfg[key]} but model {key}={getattr(self, key)}")
            self.stride = cfg["stride"]
        self.load_state_dict(checkpoint["state_dict"])
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Input must have shape [N, W, D]")
        batch, seq_len, dim = x.shape
        if dim != self.clip_dim:
            raise ValueError(f"Expected feature dimension {self.clip_dim}, got {dim}")
        if seq_len < 1:
            raise ValueError("Sequence length must be >= 1")
        if x.device != self.position_embedding.device:
            raise ValueError(f"Input is on {x.device}; model is on {self.position_embedding.device}")

        # For short sequences, process the available tokens without padding.
        length = min(self.window_size, seq_len)
        if seq_len <= self.window_size:
            starts = [0]
        else:
            starts = list(range(0, seq_len - self.window_size + 1, self.stride))
            last = seq_len - self.window_size
            if starts[-1] != last:
                starts.append(last)  # Ensure the final token is covered.

        # Batch all independent windows for efficient GPU processing.
        windows = torch.stack([x[:, s:s + length, :] for s in starts], dim=1)
        windows = windows.reshape(batch * len(starts), length, dim)
        windows = windows + self.position_embedding[:, :length, :]
        transformed = self.encoder(windows)
        transformed = transformed.reshape(batch, len(starts), length, dim)

        # Average all window-specific outputs for each original time step.
        positions = torch.tensor(
            [[s + j for j in range(length)] for s in starts],
            device=x.device, dtype=torch.long,
        ).reshape(-1)
        values = transformed.reshape(batch, -1, dim)
        output = torch.zeros_like(x)
        output = output.index_add(1, positions, values)
        counts = torch.zeros(seq_len, device=x.device, dtype=x.dtype)
        counts = counts.index_add(0, positions, torch.ones_like(positions, dtype=x.dtype))
        return output / counts.clamp_min(1).view(1, seq_len, 1)


def main() -> None:
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LocalTemporalTransformer(
        clip_dim=512, window_size=4, stride=2, N=1, device=device,
    )
    x = torch.randn(1, 10, 512, device=device)

    model.eval()
    with torch.inference_mode():
        y = model(x)
    print("Device:", device)
    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(y.shape))
    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    path = Path("local_transformer_test.pt")
    model.save(path)
    restored = LocalTemporalTransformer(
        clip_dim=512, window_size=4, stride=2, N=1, device=device,
    ).load(path).eval()
    with torch.inference_mode():
        y_restored = restored(x)
    print("Saved and loaded outputs match:", torch.allclose(y, y_restored, atol=1e-6))
    assert torch.allclose(y, y_restored, atol=1e-6)

    # Verify gradients flow in training mode.
    model.train()
    model.zero_grad(set_to_none=True)
    model(x).square().mean().backward()
    assert model.position_embedding.grad is not None
    print("Backward pass: OK")


if __name__ == "__main__":
    main()
