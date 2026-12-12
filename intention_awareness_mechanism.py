"""Intention Awareness Mechanism (IAM), based on Wang & Zhao, CVPR 2026.

Input: Xf [N,T,D]. Returns: (Xint [N,T,D], qint [N,T,C+1], qa [N,T,C+1]).
Implements position/velocity/acceleration, prototype confidence, and EMA updates.

Reproduction assumptions (not specified by the paper):
* D=512 uses three 170-channel branches and two zero padding channels.
* Two-layer classifier hidden width D; ReLU between layers.
* Prototype 0 is reserved for 'normal'; logits 0..C map to prototypes 0..C.
* Prototypes start random (L2 normalized). Random prototypes give w_int ~ 0.03,
  which flattens q_a below alpha so the EMA would never fire. Therefore, in
  training only, each prototype is first set to the mean X_int of the frames
  predicted as that class (data_init=True); the paper does not specify the
  initialization. Set data_init=False for the literal random start.
* Alpha defaults to 0.7; no update when no scores exceed alpha.
* EMA updates every class including normal (paper: "for each class").
* First/last temporal differences are zero-padded; Conv1d uses kernel 3.
* EMA updates are training-only, and are detached from autograd.

Note: qint are unnormalized logits. qa is returned and used to update memory.
"""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class IntentionAwarenessMechanism(nn.Module):
    def __init__(self, N: int = 1, T: int = 10, C: int = 13,
                 beta: float = 0.1, device: str | torch.device = 'cpu',
                 D: int = 512, alpha: float = 0.7, data_init: bool = True) -> None:
        super().__init__()
        if min(N, T, C, D) < 1:
            raise ValueError('N, T, C, D must be positive')
        if D < 3:
            raise ValueError('D must be >= 3')
        if not 0 <= beta <= 1:
            raise ValueError('beta must be in [0,1]')
        if not 0 <= alpha <= 1:
            raise ValueError('alpha must be in [0,1]')
        self.N, self.T, self.C, self.D = N, T, C, D
        self.beta, self.alpha = float(beta), float(alpha)
        self.data_init = bool(data_init)
        self.device = torch.device(device)
        base, remainder = divmod(D, 3)
        self.position_dim = base
        self.velocity_dim = base
        self.acceleration_dim = base
        # Velocity is calculated from position differences, so all branches
        # must share the same width during differencing. Project position to
        # velocity width, then velocity to acceleration width as necessary.
        self.position_fc = nn.Linear(D, self.position_dim)
        self.position_to_velocity = (nn.Linear(self.position_dim, self.velocity_dim, bias=False)
                                     if self.position_dim != self.velocity_dim else nn.Identity())
        self.velocity_conv = nn.Conv1d(self.velocity_dim, self.velocity_dim, kernel_size=3, padding=1)
        self.velocity_to_acceleration = (nn.Linear(self.velocity_dim, self.acceleration_dim, bias=False)
                                         if self.velocity_dim != self.acceleration_dim else nn.Identity())
        self.acceleration_conv = nn.Conv1d(self.acceleration_dim, self.acceleration_dim, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(D, D)
        self.fc2 = nn.Linear(D, C + 1)
        self.register_buffer('Z', torch.empty(C + 1, D))
        self.register_buffer('Z_ready', torch.zeros(C + 1, dtype=torch.bool))
        self.init_parameters()
        self.init_prototypes()
        self.set_device(device)

    def init_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_uniform_(module.weight, nonlinearity='linear')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        return self

    @torch.no_grad()
    def init_prototypes(self, seed: int | None = None):
        """Initialize memory randomly; optional seed uses isolated RNG."""
        if seed is None:
            values = torch.randn_like(self.Z)
        else:
            generator = torch.Generator(device='cpu').manual_seed(seed)
            values = torch.randn(self.Z.shape, generator=generator,
                                 dtype=self.Z.dtype).to(self.Z.device)
        self.Z.copy_(F.normalize(values, dim=-1))
        self.Z_ready.fill_(not self.data_init)
        return self

    def get_prototypes(self):
        """Return an independent snapshot [C+1,D], safe to inspect."""
        return self.Z.detach().clone()

    def set_device(self, device: str | torch.device):
        self.to(device)
        self.device = torch.device(device)
        return self

    def train(self, mode: bool = True):
        return super().train(mode)

    def eval(self):
        return self.train(False)

    def save(self, path: str | Path):
        path = Path(path)
        if path.suffix != '.pt':
            raise ValueError('Checkpoint must have .pt extension')
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'state_dict': self.state_dict(), 'config': {
            'N': self.N, 'T': self.T, 'C': self.C, 'D': self.D,
            'beta': self.beta, 'alpha': self.alpha, 'data_init': self.data_init,
        }}, path)

    def load(self, path: str | Path):
        checkpoint = torch.load(path, map_location=self.Z.device, weights_only=True)
        cfg = checkpoint.get('config', {})
        for key in ('C', 'D'):
            if key in cfg and cfg[key] != getattr(self, key):
                raise ValueError(f'Checkpoint {key}={cfg[key]} != model {key}={getattr(self, key)}')
        self.load_state_dict(checkpoint['state_dict'])
        if 'beta' in cfg:
            self.beta = cfg['beta']
        if 'alpha' in cfg:
            self.alpha = cfg['alpha']
        return self

    @staticmethod
    def _temporal_difference(x: torch.Tensor):
        """Absolute adjacent difference, first timestep zero-padded."""
        return F.pad(torch.abs(x[:, 1:] - x[:, :-1]), (0, 0, 1, 0))

    @torch.no_grad()
    def bootstrap_prototypes(self, Xint, qint, valid=None):
        """Training only: set each not-yet-initialized prototype to the mean
        X_int of frames whose predicted class is that class. valid: [N,T] bool."""
        if not self.data_init or bool(self.Z_ready.all()):
            return
        predicted = qint.argmax(dim=-1)
        for c in range(self.C + 1):
            if self.Z_ready[c]:
                continue
            selected = predicted == c
            if valid is not None:
                selected = selected & valid
            if selected.any():
                self.Z[c].copy_(F.normalize(Xint[selected].mean(dim=0), dim=-1))
                self.Z_ready[c] = True

    @torch.no_grad()
    def ema_update(self, Xint, qa, valid=None):
        """Z[c] <- (1-beta) Z[c] + beta * mean(X_int where q_a[:,c] > alpha), all classes."""
        for c in range(self.C + 1):
            selected = qa[..., c] > self.alpha
            if valid is not None:
                selected = selected & valid
            if selected.any():
                center = Xint[selected].mean(dim=0)
                self.Z[c].mul_(1 - self.beta).add_(center, alpha=self.beta)
                self.Z_ready[c] = True

    def forward(self, Xf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if Xf.ndim != 3 or Xf.shape[-1] != self.D:
            raise ValueError(f'Expected [N,T,{self.D}], got {tuple(Xf.shape)}')
        if Xf.device != self.Z.device:
            raise ValueError(f'Input on {Xf.device}, model on {self.Z.device}')

        Xp = self.position_fc(Xf)
        v_source = self.position_to_velocity(Xp)
        Xv_diff = self._temporal_difference(v_source)
        Xv_gate = torch.sigmoid(self.velocity_conv(Xv_diff.transpose(1, 2)).transpose(1, 2))
        Xv = Xv_gate * Xv_diff
        a_source = self.velocity_to_acceleration(Xv)
        Xa_diff = self._temporal_difference(a_source)
        Xa_gate = torch.sigmoid(self.acceleration_conv(Xa_diff.transpose(1, 2)).transpose(1, 2))
        Xa = Xa_gate * Xa_diff
        Xint = F.pad(torch.cat((Xp, Xv, Xa), dim=-1), (0, self.D - 3*self.position_dim))
        qint = self.fc2(F.relu(self.fc1(Xint)))

        if self.training:
            self.bootstrap_prototypes(Xint.detach(), qint.detach())
        # Snapshot avoids in-place modification of memory needed for backward.
        prototypes = self.Z.detach().clone()
        predicted = qint.argmax(dim=-1)
        chosen = prototypes[predicted]
        w_int = F.cosine_similarity(Xint, chosen, dim=-1, eps=1e-8).unsqueeze(-1)
        qa = torch.softmax(qint * w_int, dim=-1)

        if self.training and self.beta > 0:
            self.ema_update(Xint.detach(), qa.detach())
        return Xint, qint, qa


def main():
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = IntentionAwarenessMechanism(N=1, T=10, C=13, D=512,
                                        beta=0.1, alpha=0.07, device=device)
    Xf = torch.randn(1, 10, 512, device=device)
    print('Device:', device)
    print('Xf:', tuple(Xf.shape))
    before = model.get_prototypes()
    model.train()
    Xint, qint, qa = model(Xf)
    print('Xint:', tuple(Xint.shape))
    print('qint:', tuple(qint.shape))
    print('Z:', tuple(model.get_prototypes().shape))
    assert Xint.shape == (1, 10, 512)
    assert qint.shape == (1, 10, 14)
    assert torch.isfinite(Xint).all() and torch.isfinite(qint).all()
    print('Training changed anomaly prototypes:',
          not torch.equal(before[1:], model.get_prototypes()[1:]))
    assert not torch.equal(before[1:], model.get_prototypes()[1:])
    model.eval()
    frozen = model.get_prototypes()
    with torch.no_grad():
        Xint_eval, qint_eval, _ = model(Xf)
    assert torch.equal(frozen, model.get_prototypes())
    print('Evaluation leaves prototypes unchanged: OK')
    model.train()
    model.zero_grad(set_to_none=True)
    model(Xf)[1].square().mean().backward()
    assert model.fc2.weight.grad is not None
    assert model.Z.grad is None
    print('Backward gradients: FC yes, prototypes no: OK')
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / 'iam_test.pt'
        model.eval().save(checkpoint)
        restored = IntentionAwarenessMechanism(N=1, T=10, C=13, D=512,
                                               beta=0.1, alpha=0.07, device=device).load(checkpoint).eval()
        with torch.no_grad():
            xi2, qi2, _ = restored(Xf)
        assert torch.allclose(Xint_eval, xi2, atol=1e-6)
        assert torch.allclose(qint_eval, qi2, atol=1e-6)
        assert torch.equal(model.Z, restored.Z)
    print('Save/load: OK')


if __name__ == '__main__':
    main()
