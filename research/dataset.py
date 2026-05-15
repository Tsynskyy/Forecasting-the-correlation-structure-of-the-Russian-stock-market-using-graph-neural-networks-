import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path

WINDOW  = 20
HORIZON = 5
TOP_K   = 8
MIN_CORR = 0.2


def build_edge_index(corr_matrix: np.ndarray, top_k: int, min_corr: float):
    n = corr_matrix.shape[0]
    abs_corr = np.abs(corr_matrix.copy())
    np.fill_diagonal(abs_corr, 0.0)

    edges, weights = [], []
    for i in range(n):
        row = abs_corr[i]
        top_idx = np.argsort(row)[-top_k:]
        for j in top_idx:
            if row[j] >= min_corr:
                edges.append([i, j])
                edges.append([j, i])
                weights.append(float(row[j]))
                weights.append(float(row[j]))

    if not edges:
        edges  = [[i, j] for i in range(n) for j in range(n) if i != j]
        weights = [1.0] * len(edges)

    edge_index  = torch.tensor(edges,  dtype=torch.long).T.contiguous()
    edge_weight = torch.tensor(weights, dtype=torch.float32)
    return edge_index, edge_weight


def triu_to_matrix(triu_values: np.ndarray, n: int) -> np.ndarray:
    mat = np.zeros((n, n), dtype=np.float32)
    idx = np.triu_indices(n, k=1)
    mat[idx] = triu_values
    mat = mat + mat.T
    np.fill_diagonal(mat, 1.0)
    return mat


class CorrelationDataset(Dataset):
    def __init__(self, returns: pd.DataFrame,
                 window: int = WINDOW, horizon: int = HORIZON,
                 top_k: int = TOP_K, min_corr: float = MIN_CORR):
        self.data     = returns.values.astype(np.float32) # (T, N)
        self.columns  = returns.columns.tolist()
        self.n        = returns.shape[1]
        self.window   = window
        self.horizon  = horizon
        self.top_k    = top_k
        self.min_corr = min_corr
        self.triu_idx = np.triu_indices(self.n, k=1)

    def __len__(self):
        return len(self.data) - self.window - self.horizon + 1

    def __getitem__(self, idx):
        x_raw = self.data[idx : idx + self.window] # (W, N)
        y_raw = self.data[idx + self.window :
                          idx + self.window + self.horizon] # (H, N)

        x = torch.tensor(x_raw.T[:, :, np.newaxis])

        with np.errstate(invalid="ignore", divide="ignore"):
            corr_in = np.corrcoef(x_raw.T)
        corr_in = np.nan_to_num(corr_in, nan=0.0)
        edge_index, edge_weight = build_edge_index(
            corr_in, self.top_k, self.min_corr
        )

        if self.horizon >= 2:
            with np.errstate(invalid="ignore", divide="ignore"):
                corr_out = np.corrcoef(y_raw.T)
        else:
            r = y_raw[0]
            std = r.std() + 1e-8
            r_norm = r / std
            corr_out = np.outer(r_norm, r_norm)
            corr_out = np.clip(corr_out, -1.0, 1.0)

        corr_out = np.nan_to_num(corr_out, nan=0.0)
        np.fill_diagonal(corr_out, 1.0)

        y_triu = torch.tensor(corr_out[self.triu_idx], dtype=torch.float32)
        y_full = torch.tensor(corr_out.astype(np.float32))

        return x, edge_index, edge_weight, y_triu, y_full


def make_splits(returns_path: str | Path,
                train_end: str = "2024-12-31",
                val_end:   str = "2025-12-31",
                **kwargs):
    returns = pd.read_csv(returns_path, index_col=0, parse_dates=True)

    train = returns[returns.index <= train_end]
    val   = returns[(returns.index > train_end) & (returns.index <= val_end)]
    test  = returns[returns.index > val_end]

    print(f"Train {len(train)} дней, val: {len(val)} дней, test: {len(test)} дней")
    print(f"Акций: {returns.shape[1]}")

    train_ds = CorrelationDataset(train, **kwargs)
    val_ds   = CorrelationDataset(val,   **kwargs)
    test_ds  = CorrelationDataset(test,  **kwargs) if len(test) > 30 else None

    return train_ds, val_ds, test_ds, returns.columns.tolist()


if __name__ == "__main__":
    DATA_DIR = Path(__file__).parent / "data"
    train_ds, val_ds, _, cols = make_splits(DATA_DIR / "returns.csv")

    x, ei, ew, y_triu, y_full = train_ds[0]
    print(f"\nпример 0:")
    print(f" x.shape = {x.shape}")
    print(f" edge_index = {ei.shape}  ({ei.shape[1]} рeбер)")
    print(f" y_triu.shape = {y_triu.shape}")
    print(f" y_full.shape = {y_full.shape}")
