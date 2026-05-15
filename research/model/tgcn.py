import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


class TGCN(nn.Module):
    def __init__(self, num_nodes: int, in_features: int = 1,
                 gcn_hidden: int = 32, gru_hidden: int = 64,
                 head_activation: str = "tanh",
                 temperature: float = 2.0):
        super().__init__()
        self.num_nodes = num_nodes
        self.head_activation = head_activation
        self.temperature = temperature

        self.gcn = GCNConv(in_features, gcn_hidden)
        self.gru = nn.GRU(gcn_hidden, gru_hidden, batch_first=True)
        self.dropout = nn.Dropout(0.2)

        if head_activation == "log_cholesky":
            out_dim = num_nodes * (num_nodes + 1) // 2
        else:
            out_dim = num_nodes * (num_nodes - 1) // 2

        self.fc = nn.Sequential(
            nn.Linear(gru_hidden * num_nodes, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, out_dim),
        )

        if head_activation == "log_cholesky":
            tril_idx = torch.tril_indices(num_nodes, num_nodes, offset=0)
            triu_idx = torch.triu_indices(num_nodes, num_nodes, offset=1)
            self.register_buffer("tril_rows", tril_idx[0])
            self.register_buffer("tril_cols", tril_idx[1])
            self.register_buffer("triu_rows", triu_idx[0])
            self.register_buffer("triu_cols", triu_idx[1])
            self.register_buffer("diag_mask", tril_idx[0] == tril_idx[1])

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor | None = None,
                return_z: bool = False) -> torch.Tensor:
        batch, nodes, seq_len, features = x.shape

        gcn_out = []
        for t in range(seq_len):
            xt = x[:, :, t, :].reshape(batch * nodes, features)
            ht = self.gcn(xt, edge_index, edge_weight)
            ht = torch.relu(ht)
            gcn_out.append(ht.reshape(batch, nodes, -1))

        gcn_seq = torch.stack(gcn_out, dim=1)

        gcn_seq = gcn_seq.permute(0, 2, 1, 3).reshape(batch * nodes, seq_len, -1)

        _, h = self.gru(gcn_seq)
        h = h.squeeze(0)
        h = h.reshape(batch, nodes * h.shape[-1])

        h = self.dropout(h)
        raw = self.fc(h)

        if return_z:
            return raw

        if self.head_activation == "tanh":
            return torch.tanh(raw)
        elif self.head_activation == "fisher_z":
            return torch.tanh(raw)
        elif self.head_activation == "scaled_tanh":
            return torch.tanh(raw / self.temperature)
        elif self.head_activation == "log_cholesky":
            return self._log_cholesky_to_triu(raw)
        else:
            raise ValueError(f"Unknown head: {self.head_activation}")

    def _log_cholesky_to_triu(self, raw: torch.Tensor) -> torch.Tensor:
        batch = raw.shape[0]
        n = self.num_nodes

        L_vals = torch.where(self.diag_mask, torch.exp(raw), raw)

        L = raw.new_zeros(batch, n, n)
        L[:, self.tril_rows, self.tril_cols] = L_vals

        Sigma = L @ L.transpose(-1, -2)

        diag_sigma = torch.diagonal(Sigma, dim1=-2, dim2=-1)
        d_inv = torch.rsqrt(diag_sigma.clamp(min=1e-12))
        R = Sigma * d_inv.unsqueeze(-1) * d_inv.unsqueeze(-2)

        return R[:, self.triu_rows, self.triu_cols]
