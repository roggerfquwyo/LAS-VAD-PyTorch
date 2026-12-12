"""Category-agnostic (coarse-grained) frame classifier: q_b = sigmoid(FC(Xf))."""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn


class CoarseGrainedClassifier(nn.Module):
    def __init__(self, N: int = 1, T: int = 10, D: int = 512,
                 device: str | torch.device = 'cpu') -> None:
        super().__init__()
        if min(N, T, D) < 1:
            raise ValueError('N, T and D must be positive')
        self.N, self.T, self.D = N, T, D
        self.fc = nn.Linear(D, 2)
        self.init_parameters()
        self.set_device(device)

    def init_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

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
        if path.suffix != '.pt':
            raise ValueError('Checkpoint filename must end in .pt')
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'state_dict': self.state_dict(),
                    'config': {'N': self.N, 'T': self.T, 'D': self.D}}, path)

    def load(self, path: str | Path):
        checkpoint = torch.load(path, map_location=self.fc.weight.device, weights_only=True)
        if checkpoint.get('config', {}).get('D', self.D) != self.D:
            raise ValueError('Checkpoint feature dimension D does not match')
        self.load_state_dict(checkpoint['state_dict'])
        return self

    def forward(self, Xf: torch.Tensor) -> torch.Tensor:
        if Xf.ndim != 3 or Xf.shape[-1] != self.D:
            raise ValueError(f'Expected [batch, time, {self.D}], got {tuple(Xf.shape)}')
        if Xf.device != self.fc.weight.device:
            raise ValueError(f'Input on {Xf.device}, model on {self.fc.weight.device}')
        return torch.sigmoid(self.fc(Xf))  # [B, T, 2]


def main() -> None:
    from local_temporal_transformer import LocalTemporalTransformer
    from gcn_equation1 import GlobalGCN

    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.randn(1, 10, 512, device=device)
    local = LocalTemporalTransformer(clip_dim=512, window_size=4, stride=2, N=1, device=device)
    gcn = GlobalGCN(N=1, T=10, D=512, device=device)
    classifier = CoarseGrainedClassifier(N=1, T=10, D=512, device=device)

    local.eval(); gcn.eval(); classifier.eval()
    with torch.inference_mode():
        Xh = local(x)
        Xf = gcn(Xh)
        qb = classifier(Xf)
    print('Device:', device)
    print('X:', tuple(x.shape), 'Xh:', tuple(Xh.shape),
          'Xf:', tuple(Xf.shape), 'q_b:', tuple(qb.shape))
    assert qb.shape == (1, 10, 2)
    assert torch.isfinite(qb).all() and ((qb >= 0) & (qb <= 1)).all()

    path = Path('coarse_classifier_test.pt')
    try:
        classifier.save(path)
        restored = CoarseGrainedClassifier(N=1, T=10, D=512, device=device).load(path).eval()
        with torch.inference_mode():
            assert torch.allclose(qb, restored(Xf), atol=1e-6)
        print('Checkpoint save/load: OK')
    finally:
        path.unlink(missing_ok=True)

    local.train(); gcn.train(); classifier.train()
    loss = classifier(gcn(local(x))).square().mean()
    loss.backward()
    assert classifier.fc.weight.grad is not None
    assert gcn.W.grad is not None
    assert local.position_embedding.grad is not None
    print('End-to-end backward pass: OK')


if __name__ == '__main__':
    main()
