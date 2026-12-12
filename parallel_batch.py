"""True parallel forward of variable-length LAS-VAD videos, with masked GCN.

The local Transformer packs valid overlapping windows across all videos into
one encoder call. ACC and losses remain independent for each video.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from anomaly_connected_component import AnomalyConnectedComponent
from cross_modal_cosine_similarity import cross_modal_cosine_similarity


def local_forward(local, x, lengths):
    B, T, D = x.shape
    windows, owners, positions = [], [], []
    for b, t in enumerate(lengths):
        w = min(local.window_size, t)
        starts = [0] if t <= w else list(range(0, t-w+1, local.stride))
        if starts[-1] != t-w:
            starts.append(t-w)
        for st in starts:
            # For videos shorter than the configured window, pad their window.
            # They are grouped by actual window length to avoid attention padding.
            windows.append(x[b, st:st+w])
            owners.append(b)
            positions.append((st, w))
    output = x.new_zeros(B, T, D)
    counts = x.new_zeros(B, T, 1)
    for w in sorted(set(length for _, length in positions)):
        ids = [i for i, (_, length) in enumerate(positions) if length == w]
        stacked = torch.stack([windows[i] for i in ids])
        transformed = local.encoder(stacked + local.position_embedding[:, :w])
        # index_add on flattened [B*T,D] retains autograd.
        flat_indices = torch.tensor([owners[i]*T+positions[i][0]+j
                                     for i in ids for j in range(w)], device=x.device)
        output = output.reshape(B*T, D).index_add(0, flat_indices, transformed.reshape(-1,D)).reshape(B,T,D)
        ones = x.new_ones(len(flat_indices),1)
        counts = counts.reshape(B*T,1).index_add(0, flat_indices, ones).reshape(B,T,1)
    return output / counts.clamp_min(1)


def gcn_forward(gcn, xh, lengths):
    B, T, D = xh.shape
    valid = torch.arange(T, device=xh.device)[None, :] < torch.tensor(lengths, device=xh.device)[:,None]
    norm = F.normalize(xh, dim=-1, eps=1e-8)
    sim = norm @ norm.transpose(-1,-2)
    if gcn.similarity_threshold is not None:
        sim = F.threshold(sim, gcn.similarity_threshold, 0.0)
    # Softmax must exclude padded keys, not merely zero their similarity.
    adj = torch.softmax(sim.masked_fill(~valid[:,None,:], -torch.inf), dim=-1)
    z = (adj @ xh) @ gcn.W
    if gcn.use_residual:
        z = z + xh
    return F.gelu(z) * valid.unsqueeze(-1)


def iam_forward(iam, xf, lengths):
    B, T, D = xf.shape
    valid = torch.arange(T, device=xf.device)[None,:] < torch.tensor(lengths,device=xf.device)[:,None]
    xp = iam.position_fc(xf)
    vsrc = iam.position_to_velocity(xp)
    vd = iam._temporal_difference(vsrc) * valid.unsqueeze(-1)
    xv = torch.sigmoid(iam.velocity_conv(vd.transpose(1,2)).transpose(1,2)) * vd
    asrc = iam.velocity_to_acceleration(xv)
    ad = iam._temporal_difference(asrc) * valid.unsqueeze(-1)
    xa = torch.sigmoid(iam.acceleration_conv(ad.transpose(1,2)).transpose(1,2)) * ad
    xint = F.pad(torch.cat((xp,xv,xa),dim=-1), (0, D-3*iam.position_dim))
    qint = iam.fc2(F.relu(iam.fc1(xint)))
    if iam.training:
        iam.bootstrap_prototypes(xint.detach(), qint.detach(), valid)
    chosen = iam.Z.detach().clone()[qint.argmax(-1)]
    weights = F.cosine_similarity(xint, chosen, dim=-1, eps=1e-8).unsqueeze(-1)
    qa = torch.softmax(qint * weights, dim=-1)
    if iam.training and iam.beta > 0:
        iam.ema_update(xint.detach(), qa.detach(), valid)
    return xint, qint, qa


def parallel_forward(system, x, lengths):
    B, T, D = x.shape
    assert B == len(lengths) and all(0 < t <= T for t in lengths)
    xh = local_forward(system.local, x, lengths)
    xf = gcn_forward(system.gcn, xh, lengths)
    qb = system.coarse(xf)
    qm = system.fine(xf)
    ql = cross_modal_cosine_similarity(xf, system.text_features)
    xint, qint, qa = iam_forward(system.iam, xf, lengths)
    pf = (qm + qa + ql)/3
    # Connected components must never connect frames belonging to different videos.
    pseudos = []
    for b, t in enumerate(lengths):
        acc = AnomalyConnectedComponent(N=1,T=t,D=D,k1=system.acc_eta,
                                       k2=system.acc_tau,device=str(system.device))
        g = acc.compute_pseudo_labels(xf[b:b+1,:t].detach(),
                                      ql[b:b+1,:t].detach(),pf[b:b+1,:t].detach())
        pseudos.append(F.pad(g,(0,0,0,T-t)))
    pseudo = torch.cat(pseudos,dim=0)
    return dict(xf=xf,qb=qb,qm=qm,ql=ql,xint=xint,qint=qint,qa=qa,pf=pf,pseudo=pseudo)
