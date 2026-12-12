"""Anomaly-connected components (ACC), LAS-VAD Section 3.3."""
from __future__ import annotations


import torch
import torch.nn.functional as F


class AnomalyConnectedComponent:
    """Generate one-hot frame pseudo-labels using connected components.

    Inputs: Xf [N,T,D], ql [N,T,C+1], pf [N,T,C+1].
    Output: g [N,T,C+1]. The first class (index 0) is normal.
    """

    def __init__(self, N: int, D: int, T: int, k1: float,
                 k2: float, device: str = "cpu"):
        if min(N, D, T) <= 0:
            raise ValueError("N, D and T must be positive")
        self.N, self.D, self.T = N, D, T
        self.k1, self.k2 = float(k1), float(k2)
        self.set_device(device)

    def set_device(self, device: str):
        if str(device).lower() == "gpu":
            device = "cuda"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")

    @staticmethod
    def _connected_components(adjacency: torch.Tensor):
        """Iterative DFS; adjacency is a symmetric boolean [T,T] matrix."""
        graph = adjacency.detach().to("cpu").tolist()
        seen = [False] * len(graph)
        components = []
        for start in range(len(graph)):
            if seen[start]:
                continue
            seen[start] = True
            stack, component = [start], []
            while stack:
                vertex = stack.pop()
                component.append(vertex)
                for neighbor, linked in enumerate(graph[vertex]):
                    if linked and not seen[neighbor]:
                        seen[neighbor] = True
                        stack.append(neighbor)
            components.append(component)
        return components

    @torch.no_grad()
    def compute_pseudo_labels(self, Xf: torch.Tensor,
                              ql: torch.Tensor,
                              pf: torch.Tensor) -> torch.Tensor:
        """Return one-hot pseudo-labels [N,T,C+1].

        The paper specifies cosine similarity for frame-to-prototype
        matching here; the exact metric is not explicit, so cosine is
        used consistently with Equation (12).
        """
        if Xf.shape != (self.N, self.T, self.D):
            raise ValueError(f"Xf must have shape {(self.N, self.T, self.D)}")
        if ql.ndim != 3 or ql.shape[:2] != (self.N, self.T):
            raise ValueError("ql must have shape [N,T,C+1]")
        if pf.shape != ql.shape:
            raise ValueError("pf must have the same shape as ql")
        if ql.shape[-1] < 2:
            raise ValueError("At least normal and one anomaly category required")
        if not all(torch.is_floating_point(x) for x in (Xf, ql, pf)):
            raise TypeError("All inputs must be floating-point tensors")

        Xf = Xf.to(self.device)
        ql = ql.to(self.device)
        pf = pf.to(self.device)
        if not all(torch.isfinite(x).all().item() for x in (Xf, ql, pf)):
            raise ValueError("Inputs must contain only finite values")

        # Eq. (12): visual cosine similarity, [N,T,T].
        features = F.normalize(Xf, p=2, dim=-1)
        Av = torch.bmm(features, features.transpose(1, 2))

        # Eq. (13): max_c min(ql[i,c], ql[j,c]).
        # Broadcast pairwise over the two temporal axes.
        semantic = torch.minimum(ql.unsqueeze(2), ql.unsqueeze(1))
        semantic = semantic.max(dim=-1).values
        enhanced = Av * (1.0 + self.k1 * semantic)

        # Undirected graph; isolated vertices form singleton components.
        adjacency = enhanced > self.k2
        adjacency = adjacency | adjacency.transpose(1, 2)

        g = torch.zeros_like(pf)
        for b in range(self.N):
            components = self._connected_components(adjacency[b])
            feature_prototypes = []
            category_indices = []
            for component in components:
                ids = torch.tensor(component, dtype=torch.long,
                                   device=self.device)
                feature_prototypes.append(Xf[b, ids].mean(dim=0))
                # Average the component's fine-grained scores, then argmax.
                mean_scores = pf[b, ids].mean(dim=0)
                category_indices.append(mean_scores.argmax())

            prototypes = torch.stack(feature_prototypes)  # [r,D]
            categories = torch.stack(category_indices)     # [r]
            similarities = features[b] @ F.normalize(
                prototypes, p=2, dim=-1).T                 # [T,r]
            closest_component = similarities.argmax(dim=-1)
            labels = categories[closest_component]          # [T]
            g[b] = F.one_hot(labels, num_classes=pf.shape[-1]).to(pf.dtype)
        return g


def main():
    torch.manual_seed(7)
    N, T, D, C = 2, 10, 512, 13
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AnomalyConnectedComponent(N=N, D=D, T=T,
                                      k1=0.5, k2=0.9, device=device)

    # Three deliberately coherent visual groups for each video.
    centers = F.normalize(torch.randn(N, 3, D, device=device), dim=-1)
    group_ids = torch.tensor([0, 0, 0, 1, 1, 1, 1, 2, 2, 2], device=device)
    Xf = centers[:, group_ids] + 0.01 * torch.randn(N, T, D, device=device)
    ql = torch.rand(N, T, C + 1, device=device)
    pf = torch.rand(N, T, C + 1, device=device)
    pf[:, :3, 0] += 2.0     # normal
    pf[:, 3:7, 4] += 2.0    # anomaly category 4
    pf[:, 7:, 9] += 2.0     # anomaly category 9

    g = model.compute_pseudo_labels(Xf, ql, pf)
    print("Device:", device)
    print("Xf:", tuple(Xf.shape), "ql:", tuple(ql.shape),
          "pf:", tuple(pf.shape), "g:", tuple(g.shape))
    print("Pseudo-label indices:\n", g.argmax(dim=-1))
    assert g.shape == (N, T, C + 1)
    assert torch.all(g.sum(dim=-1) == 1)
    print("Test passed.")


if __name__ == "__main__":
    main()
