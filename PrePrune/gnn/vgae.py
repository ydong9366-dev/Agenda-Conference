import torch
import torch.nn.functional as F


class GATEncoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, latent_dim, heads=4):
        super().__init__()
        embedding_dim = hidden_channels * heads
        self.input_proj = torch.nn.Linear(in_channels, embedding_dim)
        self.attention = torch.nn.MultiheadAttention(
            embedding_dim,
            heads,
            dropout=0.5,
            batch_first=True,
        )
        self.input_norm = torch.nn.LayerNorm(embedding_dim)
        self.mu_proj = torch.nn.Linear(embedding_dim, latent_dim)
        self.logstd_proj = torch.nn.Linear(embedding_dim, latent_dim)
        self.dropout = 0.5

    def forward(self, x, edge_index):
        hidden = self.input_proj(x)
        node_count = hidden.size(0)
        allowed = torch.eye(node_count, dtype=torch.bool, device=hidden.device)
        if edge_index.numel() > 0:
            source, target = edge_index.to(hidden.device)
            allowed[target, source] = True

        attended, _ = self.attention(
            hidden.unsqueeze(0),
            hidden.unsqueeze(0),
            hidden.unsqueeze(0),
            attn_mask=~allowed,
            need_weights=False,
        )
        hidden = self.input_norm(hidden + attended.squeeze(0))
        hidden = F.elu(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        mu = self.mu_proj(hidden)
        logstd = torch.clamp(self.logstd_proj(hidden), min=-6.0, max=2.0)
        return mu, logstd


class VGAE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, latent_dim, edge_feature_dim=0):
        super().__init__()
        self.edge_feature_dim = edge_feature_dim

        self.encoder = GATEncoder(
            in_channels,
            hidden_channels,
            latent_dim
        )

        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(latent_dim * 3 + edge_feature_dim, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_channels, 1)
        )

    def reparameterize(self, mu, logstd):
        if self.training:
            std = torch.exp(logstd)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def encode(self, x, edge_index, sample=True):
        mu, logstd = self.encoder(x, edge_index)
        z = self.reparameterize(mu, logstd) if sample else mu
        return z, mu, logstd

    def decode(self, z, task_idx=None, edge_features=None, task_z=None):
        num_nodes = z.size(0)

        if num_nodes == 0:
            return torch.zeros((0, 0), device=z.device)

        # The graph contains agent nodes only, so the task context must not be
        # taken from an arbitrary agent such as the last node.
        if task_z is None:
            task_z = z.mean(dim=0) if task_idx is None else z[task_idx]

        zt_expanded = task_z.unsqueeze(0).expand(num_nodes, -1)
        z_src = z.unsqueeze(1).expand(-1, num_nodes, -1)
        z_tgt = z.unsqueeze(0).expand(num_nodes, -1, -1)
        z_task = zt_expanded.unsqueeze(0).expand(num_nodes, num_nodes, -1)

        if edge_features is None:
            edge_features = z.new_zeros((num_nodes, num_nodes, self.edge_feature_dim))
        elif edge_features.dim() == 2:
            edge_features = edge_features.unsqueeze(-1)

        edge_input = torch.cat([z_src, z_tgt, z_task, edge_features], dim=-1)
        hidden = torch.relu(self.decoder[0](edge_input))
        logits = self.decoder[2](hidden)
        prob_matrix = torch.sigmoid(logits).squeeze(-1)
        return prob_matrix

    def kl_loss(self, mu, logstd):
        logstd = torch.clamp(logstd, min=-6.0, max=2.0)
        return -0.5 * torch.mean(
            torch.sum(
                1 + 2 * logstd - mu ** 2 - torch.exp(2 * logstd),
                dim=1
            )
        )
