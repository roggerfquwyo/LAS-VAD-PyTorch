"""Category-aware (fine-grained) frame classifier: q_m = softmax(FC(Xf))."""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn


class FineGrainedClassifier(nn.Module):
    def __init__(self, N: int = 1, T: int = 10, D: int = 512,
                 device: str | torch.device = 'cpu', num_categories: int = 14) -> None:
        super().__init__()
        if min(N, T, D, num_categories) < 1:
            raise ValueError('N, T, D and num_categories must be positive')
        self.N, self.T, self.D = N, T, D
        self.num_categories = num_categories  # Includes normal category.
        self.fc = nn.Linear(D, num_categories)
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
                    'config': {'N': self.N, 'T': self.T, 'D': self.D,
                               'num_categories': self.num_categories}}, path)

    def load(self, path: str | Path):
        checkpoint = torch.load(path, map_location=self.fc.weight.device, weights_only=True)
        config = checkpoint.get('config', {})
        for key in ('D', 'num_categories'):
            if config.get(key, getattr(self, key)) != getattr(self, key):
                raise ValueError(f'Checkpoint {key} does not match model')
        self.load_state_dict(checkpoint['state_dict'])
        return self

    def forward(self, Xf: torch.Tensor) -> torch.Tensor:
        if Xf.ndim != 3 or Xf.shape[-1] != self.D:
            raise ValueError(f'Expected [batch, time, {self.D}], got {tuple(Xf.shape)}')
        if Xf.device != self.fc.weight.device:
            raise ValueError(f'Input on {Xf.device}, model on {self.fc.weight.device}')
        return torch.softmax(self.fc(Xf), dim=-1)  # [B, T, C+1]


def main() -> None:
    from local_temporal_transformer import LocalTemporalTransformer
    from gcn_equation1 import GlobalGCN

    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.randn(1, 10, 512, device=device)
    local = LocalTemporalTransformer(clip_dim=512, window_size=4, stride=2, N=1, device=device)
    gcn = GlobalGCN(N=1, T=10, D=512, device=device)
    classifier = FineGrainedClassifier(N=1, T=10, D=512, device=device, num_categories=14)

    local.eval(); gcn.eval(); classifier.eval()
    with torch.inference_mode():
        Xh = local(x)
        Xf = gcn(Xh)
        qm = classifier(Xf)
    print('Device:', device)
    print('X:', tuple(x.shape), 'Xh:', tuple(Xh.shape),
          'Xf:', tuple(Xf.shape), 'q_m:', tuple(qm.shape))
    assert qm.shape == (1, 10, 14)
    assert torch.isfinite(qm).all()
    assert torch.allclose(qm.sum(dim=-1), torch.ones_like(qm[..., 0]), atol=1e-6)

    path = Path('fine_classifier_test.pt')
    try:
        classifier.save(path)
        restored = FineGrainedClassifier(N=1, T=10, D=512, device=device,
                                         num_categories=14).load(path).eval()
        with torch.inference_mode():
            assert torch.allclose(qm, restored(Xf), atol=1e-6)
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
