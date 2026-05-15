import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines import rolling_corr, ewma_corr, ledoit_wolf_corr
from dataset import build_edge_index, triu_to_matrix
from model.tgcn import TGCN

WINDOW     = 20
TOP_K      = 8
MIN_CORR   = 0.2
GCN_HIDDEN = 32
GRU_HIDDEN = 64
METHOD_WIN = 60

DATA_DIR = Path(__file__).parent / "data"
CKPT_DIR = Path(__file__).parent / "checkpoints"
WEB_OUT  = Path(__file__).parent.parent / "web" / "public" / "data"

PERIODS = {
    "calm":   ("2025-01-01", "2025-12-31"),
    "stress": ("2026-01-01", "2026-12-31"),
}

HEAD_FILE_SUF = {"tanh": "", "fisher_z": "_fz", "scaled_tanh": "_st",
                 "log_cholesky": "_lc"}

SECTORS = {
    "LKOH": "Нефть/газ", "GAZP": "Нефть/газ", "ROSN": "Нефть/газ",
    "NVTK": "Нефть/газ", "TATN": "Нефть/газ", "SNGS": "Нефть/газ",
    "TRNFP": "Нефть/газ",
    "GMKN": "Металлы", "CHMF": "Металлы", "NLMK": "Металлы",
    "MAGN": "Металлы", "ALRS": "Металлы", "RUAL": "Металлы",
    "PLZL": "Металлы", "MTLR": "Металлы", "RASP": "Металлы",
    "SBER": "Финансы", "VTBR": "Финансы", "MOEX": "Финансы",
    "MGNT": "IT/ритейл",
    "MTSS": "Телеком", "RTKM": "Телеком",
    "PHOR": "Химия",
    "AFLT": "Прочие", "PIKK": "Прочие", "HYDR": "Прочие",
    "FEES": "Прочие", "IRAO": "Прочие", "AFKS": "Прочие",
}

SECTOR_COLORS = {
    "Нефть/газ": "#f59e0b",
    "Металлы":   "#10b981",
    "Финансы":   "#3b82f6",
    "IT/ритейл": "#8b5cf6",
    "Телеком":   "#06b6d4",
    "Химия":     "#f97316",
    "Прочие":    "#64748b",
}


def matrix_to_triu(m: np.ndarray, decimals: int = 4) -> list[float]:
    n = m.shape[0]
    return [round(float(m[i, j]), decimals) for i in range(n) for j in range(i + 1, n)]


def load_tgcn_models(seeds: list[int], horizon: int,
                     head: str, n_stocks: int, device):
    suf = HEAD_FILE_SUF[head]
    models = []
    for s in seeds:
        fname = f"best_model_h{horizon}_s{s}{suf}.pt" if s != 42 else \
                f"best_model_h{horizon}{suf}.pt"
        path = CKPT_DIR / fname
        if not path.exists():
            print(f" чекпойнта нет: {path}", file=sys.stderr)
            continue
        m = TGCN(num_nodes=n_stocks, in_features=1,
                 gcn_hidden=GCN_HIDDEN, gru_hidden=GRU_HIDDEN,
                 head_activation=head)
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        m.eval().to(device)
        models.append(m)
    return models


def predict_tgcn(models, hist_vals: np.ndarray,
                 device) -> np.ndarray:
    x_raw = hist_vals.astype(np.float32)
    x = torch.tensor(x_raw.T[:, :, np.newaxis]).unsqueeze(0).to(device)
    corr_in = np.corrcoef(x_raw.T)
    corr_in = np.nan_to_num(corr_in, nan=0.0)
    ei, ew = build_edge_index(corr_in, TOP_K, MIN_CORR)
    ei, ew = ei.to(device), ew.to(device)
    with torch.no_grad():
        triu_sum = None
        for m in models:
            p = m(x, ei, ew).cpu().numpy()[0]
            triu_sum = p if triu_sum is None else triu_sum + p
    return triu_sum / len(models)


def realized_triu(future_df: pd.DataFrame, cols: list[str]) -> list[float]:
    corr = future_df[cols].corr().values
    return matrix_to_triu(np.nan_to_num(corr, nan=0.0))


def baseline_triu(pred_df: pd.DataFrame, cols: list[str]) -> list[float]:
    m = pred_df.loc[cols, cols].values
    return matrix_to_triu(np.nan_to_num(m, nan=0.0))


def walkforward_period(returns: pd.DataFrame, start: str, end: str,
                       horizon: int, stride: int,
                       tgcn_models, device):
    cols   = returns.columns.tolist()
    period = returns[(returns.index >= start) & (returns.index <= end)]
    n_max  = len(period) - horizon

    dates, actuals = [], []
    preds = {"TGCN": [], "Rolling-60": [], "EWMA-60": [], "Ledoit-Wolf": []}

    anchors = list(range(0, n_max, stride))
    total   = len(anchors)

    for step, i in enumerate(anchors):
        anchor = period.index[i]
        hist   = returns[returns.index <= anchor].tail(METHOD_WIN)
        if len(hist) < METHOD_WIN:
            continue

        future = period.iloc[i + 1 : i + 1 + horizon]
        if len(future) < horizon:
            break

        actuals.append(realized_triu(future, cols))
        dates.append(str(anchor.date()))

        hist_win = returns[returns.index <= anchor].tail(WINDOW)
        if len(hist_win) == WINDOW and tgcn_models:
            raw_triu = predict_tgcn(tgcn_models, hist_win.values, device)
            full = triu_to_matrix(raw_triu, len(cols))
            preds["TGCN"].append(matrix_to_triu(np.array(full)))
        else:
            preds["TGCN"].append([0.0] * (len(cols) * (len(cols) - 1) // 2))

        preds["Rolling-60"].append(
            baseline_triu(rolling_corr(hist, window=METHOD_WIN), cols))
        preds["EWMA-60"].append(
            baseline_triu(ewma_corr(hist, span=METHOD_WIN), cols))
        preds["Ledoit-Wolf"].append(
            baseline_triu(ledoit_wolf_corr(hist, window=METHOD_WIN), cols))

        if (step + 1) % 20 == 0 or step == total - 1:
            print(f"    {step + 1}/{total} дат обработано", flush=True)

    return dates, preds, actuals


def load_metrics(horizon: int, head: str) -> dict:
    suf = HEAD_FILE_SUF[head]
    csv_tgcn_name = f"TGCN-h{horizon}-ens{suf.replace('_', '-')}"
    display_map = {
        "Rolling-60":   "Rolling-60",
        "EWMA-60":      "EWMA-60",
        "Ledoit-Wolf":  "Ledoit-Wolf",
        csv_tgcn_name:  "TGCN",
    }
    result = {}
    for tag in ("calm", "stress"):
        result[tag] = {}
        for csv_path in [
            DATA_DIR / f"baseline_{tag}_h{horizon}.csv",
            DATA_DIR / f"tgcn_{tag}_h{horizon}_ens{suf}.csv",
        ]:
            if not csv_path.exists():
                print(f" метрик нет: {csv_path}", file=sys.stderr)
                continue
            df = pd.read_csv(csv_path)
            for csv_name, display_name in display_map.items():
                sub = df[df["method"] == csv_name]
                if not sub.empty and display_name not in result[tag]:
                    result[tag][display_name] = {
                        "frob_mean": round(float(sub["frob"].mean()), 4),
                        "mae_mean":  round(float(sub["mae"].mean()),  4),
                    }
    return result

def main(horizon: int, seeds: list[int], head: str, stride: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"horizon: {horizon} stride: {stride} head: {head}")
    print(f"seeds: {seeds}")

    returns = pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)
    tickers = returns.columns.tolist()
    n = len(tickers)
    print(f"тикеров {n} дней: {len(returns)}")

    tgcn_models = load_tgcn_models(seeds, horizon, head, n, device)
    if not tgcn_models:
        print("чекпойнтов нет", file=sys.stderr)
        sys.exit(1)
    print(f"моделей: {len(tgcn_models)}")

    period_data = {}
    for tag, (start, end) in PERIODS.items():
        print(f"\nпериод: {tag} ({start} → {end})")
        dates, preds, actuals = walkforward_period(
            returns, start, end, horizon, stride, tgcn_models, device
        )
        print(f"дат: {len(dates)}")
        period_data[tag] = {"dates": dates, "actual": actuals, **preds}

    metrics = load_metrics(horizon, head)

    model_names = ["TGCN", "Rolling-60", "EWMA-60", "Ledoit-Wolf"]
    payload = {
        "meta": {
            "tickers":       tickers,
            "sectors":       {t: SECTORS.get(t, "Прочие") for t in tickers},
            "sector_colors": SECTOR_COLORS,
            "horizon":       horizon,
            "models":        model_names,
            "tgcn_label":    "TGCN",
            "mock":          False,
        },
        "calm":    period_data["calm"],
        "stress":  period_data["stress"],
        "metrics": metrics,
    }

    WEB_OUT.mkdir(parents=True, exist_ok=True)
    out_path = WEB_OUT / f"predictions_h{horizon}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    size_mb = out_path.stat().st_size / 1_048_576
    print(f"\n записано: {out_path}")
    print(f" размер: {size_mb:.2f} MB")
    print(f" дат calm: {len(period_data['calm']['dates'])}, "
          f"stress: {len(period_data['stress']['dates'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5, choices=[5, 20])
    ap.add_argument("--seeds", type=str, default="42,7,123,19")
    ap.add_argument("--head", type=str, default="log_cholesky",
                    choices=["tanh", "fisher_z", "log_cholesky"])
    ap.add_argument("--stride", type=int, default=3)
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    main(args.horizon, seeds, args.head, args.stride)