import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import make_splits
from model.tgcn import TGCN

WINDOW       = 20
TOP_K        = 8
LR           = 1e-3
PATIENCE     = 15
GCN_HIDDEN   = 32
GRU_HIDDEN   = 64
TRAIN_END    = "2024-12-31"
VAL_END      = "2025-12-31"
DEFAULT_SEED = 42

DATA_DIR = Path(__file__).parent / "data"
CKPT_DIR = Path(__file__).parent / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)


def frobenius_loss(pred_triu: torch.Tensor, true_triu: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(((pred_triu - true_triu) ** 2).sum(dim=-1)).mean()


def fisher_z_loss(z_pred: torch.Tensor, rho_true: torch.Tensor,
                  eps: float = 1e-6) -> torch.Tensor:
    rho_clamped = rho_true.clamp(-1.0 + eps, 1.0 - eps)
    z_true = torch.atanh(rho_clamped)
    return torch.sqrt(((z_pred - z_true) ** 2).sum(dim=-1)).mean()


def collate_fn(batch):
    xs, eis, ews, y_trius, y_fulls = zip(*batch)
    return (torch.stack(xs), eis[0], ews[0],
            torch.stack(y_trius), torch.stack(y_fulls))


def evaluate(model: nn.Module, loader: DataLoader,
             device: torch.device, head: str) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, ei, ew, y_triu, _ in loader:
            x, ei, ew, y_triu = (x.to(device), ei.to(device),
                                 ew.to(device), y_triu.to(device))
            if head == "fisher_z":
                z_pred = model(x, ei, ew, return_z=True)
                loss = fisher_z_loss(z_pred, y_triu)
            else:
                pred = model(x, ei, ew)
                loss = frobenius_loss(pred, y_triu)
            total += loss.item()
            count += 1
    return total / max(count, 1)


def head_suffix(head: str) -> str:
    return {"tanh": "", "fisher_z": "_fz", "scaled_tanh": "_st",
            "log_cholesky": "_lc"}[head]


def ckpt_paths(horizon: int, seed: int, head: str) -> tuple[Path, Path, Path]:
    parts = [f"_s{seed}"] if seed != DEFAULT_SEED else []
    h_suf = head_suffix(head)
    if h_suf:
        parts.append(h_suf)
    suf = "".join(parts)
    return (
        CKPT_DIR / f"best_model_h{horizon}{suf}.pt",
        CKPT_DIR / f"last_model_h{horizon}{suf}.pt",
        CKPT_DIR / f"train_log_h{horizon}{suf}.csv",
    )


def train(args):
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"horizon: {args.horizon}")
    print(f"seed: {seed}")
    print(f"head: {args.head}" + (
        f" (T={args.temperature})" if args.head == "scaled_tanh" else ""))
    print(f"epochs {args.epochs}\n")

    train_ds, val_ds, _, columns = make_splits(
        DATA_DIR / "returns.csv",
        train_end=TRAIN_END,
        val_end=VAL_END,
        window=WINDOW,
        horizon=args.horizon,
        top_k=TOP_K,
    )

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)

    n_stocks = len(columns)
    print(f"акций: {n_stocks}")
    print(f"train окон: {len(train_ds)}")
    print(f"val окон: {len(val_ds)}")

    model = TGCN(num_nodes=n_stocks, in_features=1,
                 gcn_hidden=GCN_HIDDEN, gru_hidden=GRU_HIDDEN,
                 head_activation=args.head,
                 temperature=args.temperature).to(device)
    print(f"параметров: {sum(p.numel() for p in model.parameters()):,}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    best_path, last_path, log_path = ckpt_paths(args.horizon, seed, args.head)

    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "time_s"])

    best_val   = float("inf")
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_losses = []

        for x, ei, ew, y_triu, _ in train_loader:
            x, ei, ew, y_triu = (x.to(device), ei.to(device),
                                 ew.to(device), y_triu.to(device))
            optimizer.zero_grad()
            if args.head == "fisher_z":
                z_pred = model(x, ei, ew, return_z=True)
                loss = fisher_z_loss(z_pred, y_triu)
            else:
                pred = model(x, ei, ew)
                loss = frobenius_loss(pred, y_triu)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss   = evaluate(model, val_loader, device, args.head)
        elapsed    = time.time() - t0
        scheduler.step(val_loss)

        marker = ""
        if val_loss < best_val:
            best_val   = val_loss
            no_improve = 0
            torch.save(model.state_dict(), best_path)
            marker = " best"
        else:
            no_improve += 1

        print(f"epoch {epoch:3d}/{args.epochs}  "
              f"train={train_loss:.4f}  val={val_loss:.4f}  "
              f"({elapsed:.1f}s){marker}")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss, f"{elapsed:.1f}"])
        torch.save(model.state_dict(), last_path)

        if args.drive:
            import shutil
            dst = Path(args.drive) / "tgcn_checkpoints"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(best_path, dst / best_path.name)
            shutil.copy(log_path,  dst / log_path.name)

        if no_improve >= PATIENCE:
            print(f"\n early stopping, patience={PATIENCE}")
            break

    print(f"\n лучший val_loss = {best_val:.4f}")
    print(f" {best_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",      type=int,   default=100)
    p.add_argument("--horizon",     type=int,   default=5)
    p.add_argument("--seed",        type=int,   default=DEFAULT_SEED)
    p.add_argument("--head",        type=str,   default="tanh",
                   choices=["tanh", "fisher_z", "scaled_tanh", "log_cholesky"])
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--drive",       type=str,   default=None)
    args = p.parse_args()
    train(args)