"""LAS-VAD integration training demo using synthetic pre-extracted CLIP features.

Place this file beside the eight supplied block implementations. Their normal
module names are preferred; uploaded numbered filenames are also supported.

Run: python training.py --device cpu --epochs 10
Quick test (loads CLIP text once): python training.py --epochs 1 --train-size 2 --val-size 1

The random data is for pipeline verification, NOT meaningful anomaly learning.
The contrastive loss and IAM class-to-normal mapping require assumptions because
the paper states inconsistent IAM dimensions; this revision uses C+1 logits.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def import_block(module_name, class_name=None):
    """Load neighboring supplied blocks, even if uploads retain '(n)' suffixes."""
    root = Path(__file__).resolve().parent
    candidates = [root / (module_name + '.py')]
    candidates += sorted(root.glob(module_name + '(*)' + '.py'), reverse=True)
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location(module_name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return getattr(mod, class_name) if class_name else mod
    raise FileNotFoundError(f'Missing {module_name}.py beside training.py')


LocalTemporalTransformer = import_block('local_temporal_transformer', 'LocalTemporalTransformer')
GlobalGCN = import_block('gcn_equation1', 'GlobalGCN')
CoarseGrainedClassifier = import_block('coarse_grained_classifier', 'CoarseGrainedClassifier')
FineGrainedClassifier = import_block('fine_grained_classifier', 'FineGrainedClassifier')
IntentionAwarenessMechanism = import_block('intention_awareness_mechanism', 'IntentionAwarenessMechanism')
AnomalyConnectedComponent = import_block('anomaly_connected_component', 'AnomalyConnectedComponent')
cross_modal_cosine_similarity = import_block('cross_modal_cosine_similarity').cross_modal_cosine_similarity
# CLIP text encoder is loaded once at startup; its output is cached for all epochs.

CATEGORIES = ['Abuse', 'Arrest', 'Arson', 'Assault', 'Burglary', 'Explosion',
              'Fighting', 'RoadAccidents', 'Robbery', 'Shooting', 'Shoplifting',
              'Stealing', 'Vandalism', 'Normal']
ATTRIBUTES = {
    'Abuse': 'A person mistreats or intimidates another person.',
    'Arrest': 'Police officers detain and restrain a person.',
    'Arson': 'A person deliberately starts a fire, with smoke and flames.',
    'Assault': 'A person physically attacks another person.',
    'Burglary': 'A person unlawfully enters a building.',
    'Explosion': 'A sudden blast, flames, smoke, and flying debris.',
    'Fighting': 'Two or more people exchange punches or kicks.',
    'RoadAccidents': 'Vehicles collide or overturn on a road.',
    'Robbery': 'A person uses force to take another person’s belongings.',
    'Shooting': 'A person fires a gun and people seek cover.',
    'Shoplifting': 'A person conceals merchandise and leaves without paying.',
    'Stealing': 'A person takes another person’s property without permission.',
    'Vandalism': 'A person intentionally damages property.',
    'Normal': 'Ordinary daily activities in a calm scene.',
}
# Supplied text file orders Normal LAST. ACC expects Normal FIRST.
# Reorder the text embeddings rather than silently changing category indices.
NORMAL_FIRST_ORDER = [len(CATEGORIES)-1] + list(range(len(CATEGORIES)-1))


class RandomVideoDataset(Dataset):
    """Stable per-index synthetic video, variable T in [100,200].

    Each item has X [1,T,512], frame labels [1,T,1], video label [1],
    and fine video category [1] (0=normal, 1..13=anomalies).
    Binary frame labels are generated for testing, not used for dense supervision.
    """
    def __init__(self, size=12, min_t=100, max_t=200, dim=512, seed=123):
        self.size, self.min_t, self.max_t, self.dim, self.seed = size, min_t, max_t, dim, seed

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        rng = random.Random(self.seed + index)
        generator = torch.Generator().manual_seed(self.seed + index)
        t = rng.randint(self.min_t, self.max_t)
        x = F.normalize(torch.randn(1, t, self.dim, generator=generator), dim=-1)
        labels = torch.zeros(1, t, 1)
        category = rng.randint(1, 13) if index % 2 else 0
        if category:
            start = rng.randrange(0, t - 10)
            end = min(t, start + rng.randint(10, max(11, t // 3)))
            labels[:, start:end, 0] = 1
        video_binary = torch.tensor([float(labels.max().item())])
        video_category = torch.tensor([category], dtype=torch.long)
        return x, labels, video_binary, video_category


def collate_one(items):
    if len(items) != 1:
        raise ValueError('This demonstration requires DataLoader batch_size=1')
    return items[0]  # dataset already has N=1; avoid [1,1,T,D]


def topk_temporal(scores):
    t = scores.shape[1]
    k = max(t // 16, 1)
    return scores.topk(k, dim=1).values.mean(dim=1)


def contrastive_eq11_(xint, qint, top_m=5):
    """Eq 11: hardest same-predicted-class positive and top-M different negatives.

    Cosine similarity selects pairs; raw dot products score Eq. 11. For no valid anchor pairs,
    returns differentiable zero. Literal Eq 11 has negative-only denominator,
    which can yield negative loss values; this implementation preserves it.
    """
    x = xint
    predicted = qint.detach().argmax(dim=-1)
    losses = []
    for b in range(x.shape[0]):
        sim = F.normalize(x[b], dim=-1) @ F.normalize(x[b], dim=-1).T
        dots = x[b] @ x[b].T
        ids = predicted[b]
        same = ids[:, None] == ids[None, :]
        same.fill_diagonal_(False)
        different = ~ (ids[:, None] == ids[None, :])
        valid = same.any(dim=1) & different.any(dim=1)
        for t in torch.nonzero(valid, as_tuple=False).flatten().tolist():
            pos_ids = same[t].nonzero().flatten()
            positive = dots[t, pos_ids[sim[t, pos_ids].argmin()]]
            neg_ids = different[t].nonzero().flatten()
            negatives = dots[t, neg_ids[sim[t, neg_ids].topk(min(top_m, len(neg_ids))).indices]]
            losses.append(torch.logsumexp(negatives, dim=0) - positive)
    return torch.stack(losses).sum() / (x.shape[0]*x.shape[1]) if losses else xint.sum() * 0.0


def contrastive_eq11(xint, qint, top_m=5, temperature=0.1):

    x = F.normalize(xint, dim=-1)
    predicted = qint.detach().argmax(dim=-1)

    losses = []

    for b in range(x.shape[0]):

        sim = x[b] @ x[b].T
        ids = predicted[b]

        same = ids[:, None] == ids[None, :]
        same.fill_diagonal_(False)

        different = ids[:, None] != ids[None, :]

        valid = same.any(dim=1) & different.any(dim=1)

        for t in torch.nonzero(
            valid, as_tuple=False
        ).flatten().tolist():

            # Hardest positive
            pos_ids = same[t].nonzero().flatten()
            positive = sim[t, pos_ids].min()

            # Hardest negatives
            neg_ids = different[t].nonzero().flatten()

            negatives = sim[t, neg_ids].topk(
                min(top_m, len(neg_ids))
            ).values

            # Include positive in denominator
            logits = torch.cat([
                positive.reshape(1),
                negatives
            ]) / temperature

            loss = torch.logsumexp(logits, dim=0) - logits[0]

            losses.append(loss)

    if not losses:
        return xint.sum() * 0.0

    return torch.stack(losses).sum() / (
        x.shape[0] * x.shape[1]
    )

class LASVADTrainingSystem:
    def __init__(self, device, text_features, window=4, stride=2, beta=0.1,
                 acc_eta=0.5, acc_tau=0.9):
        self.device = torch.device(device)
        self.local = LocalTemporalTransformer(clip_dim=512, window_size=window,
                                               stride=stride, N=1, device=device)
        self.gcn = GlobalGCN(N=1, T=100, D=512, device=device, use_residual=True, similarity_threshold=None)
        self.coarse = CoarseGrainedClassifier(N=1, T=100, D=512, device=device)
        self.fine = FineGrainedClassifier(N=1, T=100, D=512, device=device,
                                          num_categories=14)
        self.iam = IntentionAwarenessMechanism(N=1, T=100, C=13, D=512,
                                                beta=beta, device=device)
        self.text_features = F.normalize(text_features.to(self.device), dim=-1).detach()
        assert self.text_features.shape == (14, 1024)
        self.acc_eta, self.acc_tau = acc_eta, acc_tau

    def modules(self):
        return {'local_temporal_transformer': self.local,
                'gcn_equation1': self.gcn,
                'coarse_grained_classifier': self.coarse,
                'fine_grained_classifier': self.fine,
                'intention_awareness_mechanism': self.iam}

    def set_mode(self, training):
        for module in self.modules().values():
            module.train() if training else module.eval()

    def parameters(self):
        for module in self.modules().values():
            yield from module.parameters()

    def forward(self, x):
        outputs = self.predict(x)
        xf, ql, pf = (outputs[k] for k in ('xf','ql','pf'))
        acc = AnomalyConnectedComponent(N=x.shape[0], T=x.shape[1], D=512,
                                        k1=self.acc_eta, k2=self.acc_tau,
                                        device=str(self.device))
        pseudo = acc.compute_pseudo_labels(xf.detach(), ql.detach(), pf.detach())
        return dict(outputs, pseudo=pseudo)

    def predict(self, x):
        xf = self.gcn(self.local(x))
        qb, qm = self.coarse(xf), self.fine(xf)
        ql = cross_modal_cosine_similarity(xf, self.text_features)
        xint, qint, qa = self.iam(xf)
        pf = (qm + qa + ql) / 3.0
        return dict(xf=xf,qb=qb,qm=qm,ql=ql,xint=xint,qint=qint,qa=qa,pf=pf)

    def save(self, epoch):
        directory = Path('./weights') / str(epoch)
        directory.mkdir(parents=True, exist_ok=True)
        for name, module in self.modules().items():
            module.save(directory / f'{name}.pt')
        # Fixed CLIP text encoder is not trained and need not be checkpointed.
        return directory


def calculate_losses(outputs, video_binary, video_category, lambda_reg=1.,
                     gamma_contrastive=0.0, top_m=5):
    eps = 1e-7
    qb, qm, pf = outputs['qb'], outputs['qm'], outputs['pf']
    # Eq (3): video-level binary one-hot cross entropy from top-K per channel.
    pb = topk_temporal(qb).clamp(eps, 1-eps)
    target_b = torch.stack((1-video_binary, video_binary), dim=-1)
    lags = -(target_b * pb.log()).sum(dim=-1).mean()
    # Eq (5): top-K per-category MIL cross entropy.
    pv = topk_temporal(pf)
    target = pv.gather(-1, video_category.view(-1, 1))
    # Eq. 5 is undefined for nonpositive raw cosine fusion; explicit numerical safeguard.
    lfg = -target.clamp_min(eps).log().mean()
    # Eq (6): ACC pseudo-label L1 auxiliary supervision.
    laux = (outputs['pseudo'] - qm).abs().sum(dim=-1).mean()
    # Eq (8): coarse vs fine anomaly consistency.
    lreg = (1 - pf[..., 0] - qb[..., 1]).abs().mean()
    # Eq (11): contrastive intention objective.
    lcst = contrastive_eq11(outputs['xint'], outputs['qint'], top_m)
    total = lags + lfg + laux + lambda_reg*lreg + gamma_contrastive*lcst
    return dict(total=total, ags=lags, fg=lfg, aux=laux, reg=lreg, cst=lcst)


def run_epoch(system, loader, optimizer=None, lambda_reg=1., gamma_contrastive=0.0,
              top_m=5):
    training = optimizer is not None
    system.set_mode(training)
    sums = {}
    for x, frame_labels, video_binary, video_category in loader:
        x = x.to(system.device)
        video_binary = video_binary.to(system.device)
        video_category = video_category.to(system.device)
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = system.forward(x)
            losses = calculate_losses(outputs, video_binary, video_category,
                                      lambda_reg, gamma_contrastive, top_m)
            if not torch.isfinite(losses['total']):
                raise FloatingPointError('Non-finite training/evaluation loss')
            if training:
                losses['total'].backward()
                torch.nn.utils.clip_grad_norm_(list(system.parameters()), 1.0)
                optimizer.step()
        for name, loss in losses.items():
            sums[name] = sums.get(name, 0.0) + float(loss.detach())
    return {name: value / len(loader) for name, value in sums.items()}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--train-size', type=int, default=12)
    p.add_argument('--val-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--lambda-reg', type=float, default=0.3)
    p.add_argument('--gamma-contrastive', type=float, default=0.0)
    p.add_argument('--top-m', type=int, default=5)
    p.add_argument('--acc-eta', type=float, default=0.5)
    p.add_argument('--acc-tau', type=float, default=0.9)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(42)
    random.seed(42)
    device = 'cuda' if args.device == 'gpu' else args.device
    train_data = RandomVideoDataset(size=args.train_size, seed=123)
    val_data = RandomVideoDataset(size=args.val_size, seed=9876)
    train_loader = DataLoader(train_data, batch_size=1, shuffle=True, collate_fn=collate_one)
    val_loader = DataLoader(val_data, batch_size=1, shuffle=False, collate_fn=collate_one)
    # Encode the fixed category descriptions exactly once, before training.
    text_class = import_block('clip_text_features', 'CLIPTextFeatures')
    text_encoder = text_class(device=device, categories=CATEGORIES,
                              attributes=ATTRIBUTES).eval()
    with torch.inference_mode():
        text = text_encoder()[NORMAL_FIRST_ORDER].detach().clone()
    del text_encoder
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    print(f'Cached CLIP text embeddings once: {tuple(text.shape)}', flush=True)
    system = LASVADTrainingSystem(device, text, acc_eta=args.acc_eta,
                                  acc_tau=args.acc_tau)
    optimizer = torch.optim.AdamW(system.parameters(), lr=args.lr)
    best = math.inf
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(system, train_loader, optimizer, args.lambda_reg,
                          args.gamma_contrastive, args.top_m)
        val = run_epoch(system, val_loader, None, args.lambda_reg,
                        args.gamma_contrastive, args.top_m)
        print(f'Epoch {epoch:02d} | train={train["total"]:.5f} '
              f'val={val["total"]:.5f} | '
              f'val terms: ags={val["ags"]:.4f} fg={val["fg"]:.4f} '
              f'aux={val["aux"]:.4f} reg={val["reg"]:.4f} cst={val["cst"]:.4f}',
              flush=True)
        if val['total'] < best:
            best = val['total']
            folder = system.save(epoch)
            print(f'  New best validation loss; saved individual blocks to {folder}', flush=True)
    print(f'Best validation loss: {best:.6f}')


if __name__ == '__main__':
    main()
