from __future__ import annotations

import torch


def dense_to_sparse(adj: torch.Tensor):
    if adj.numel() == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=adj.device)
        edge_weight = torch.empty((0,), dtype=adj.dtype, device=adj.device)
        return edge_index, edge_weight

    edge_index = torch.nonzero(adj != 0, as_tuple=False).t().contiguous()
    edge_weight = adj[edge_index[0], edge_index[1]]
    return edge_index, edge_weight


def edge_index_to_normalized_adj(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    if num_nodes <= 0:
        return torch.zeros((0, 0), dtype=torch.float32, device=edge_index.device)

    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=edge_index.device)
    if edge_index.numel() > 0:
        adj[edge_index[0], edge_index[1]] = 1.0

    adj.fill_diagonal_(1.0)
    degree = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
    return adj / degree
