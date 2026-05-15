import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t

from baselines import (rolling_corr, ewma_corr, ledoit_wolf_corr,
                       persistence_corr, PERSISTENCE_WINDOW)
from dataset   import build_edge_index, triu_to_matrix
from model.tgcn import TGCN

WINDOW        = 20
TOP_K         = 8
MIN_CORR      = 0.2
GCN_HIDDEN    = 32
GRU_HIDDEN    = 64
METHOD_WINDOW = 60
SHIFT_THRESH  = 0.10 

DATA_DIR = Path(__file__).parent / "data"
CKPT_DIR = Path(__file__).parent / "checkpoints"

PERIODS = {
    "calm":   ("2025-01-01", "2025-12-31"),
    "stress": ("2026-01-01", "2026-12-31"),
}


def offdiag(M: np.ndarray) -> np.ndarray:
    mask = ~np.eye(M.shape[0], dtype=bool)
    return M[mask]


def per_window_metrics(pred: np.ndarray, true: np.ndarray, base: np.ndarray) -> dict:
    p = offdiag(pred)
    t = offdiag(true)
    b = offdiag(base)

    true_shift = t - b
    pred_shift = p - b
    big = np.abs(true_shift) > SHIFT_THRESH

    if big.any():
        mae_big = float(np.abs(p[big] - t[big]).mean())
        hit     = float((np.sign(true_shift[big]) == np.sign(pred_shift[big])).mean())
    else:
        mae_big = np.nan
        hit     = np.nan

    eval_p, evec_p = np.linalg.eigh(pred)
    eval_t, evec_t = np.linalg.eigh(true)
    lambda_err = float(abs(eval_p[-1] - eval_t[-1]))
    cos_sim    = float(abs(np.dot(evec_p[:, -1], evec_t[:, -1])))

    return {
        "mae_off":       float(np.abs(p - t).mean()),
        "mae_big_shift": mae_big,
        "hit_rate_sign": hit,
        "max_pair_err":  float(np.abs(p - t).max()),
        "p95_pair_err":  float(np.quantile(np.abs(p - t), 0.95)),
        "p99_pair_err":  float(np.quantile(np.abs(p - t), 0.99)),
        "lambda1_err":   lambda_err,
        "evec1_cossim":  cos_sim,
        "n_big_pairs":   int(big.sum()),
    }


def walkforward_all(returns: pd.DataFrame, start: str, end: str,
                    models: list, device, horizon: int,
                    tgcn_method_name: str) -> list[dict]:
    period = returns[(returns.index >= start) & (returns.index <= end)]
    n = returns.shape[1]
    if len(period) < horizon + 1:
        return []

    rows = []
    for m in models:
        m.eval()
    with torch.no_grad():
        for i in range(len(period) - horizon):
            anchor = period.index[i]

            hist_tgcn = returns[returns.index <= anchor].tail(WINDOW)
            hist_base = returns[returns.index <= anchor].tail(METHOD_WINDOW)
            if len(hist_tgcn) < WINDOW or len(hist_base) < METHOD_WINDOW:
                continue

            with np.errstate(invalid="ignore", divide="ignore"):
                base = np.corrcoef(hist_tgcn.values.T)
            base = np.nan_to_num(base, nan=0.0)
            np.fill_diagonal(base, 1.0)

            x_raw = hist_tgcn.values.astype(np.float32)
            x     = torch.tensor(x_raw.T[:, :, None]).unsqueeze(0).to(device)
            ei, ew = build_edge_index(base, TOP_K, MIN_CORR)
            ei, ew = ei.to(device), ew.to(device)

            triu_sum = None
            for model in models:
                p = model(x, ei, ew).cpu().numpy()[0]
                triu_sum = p if triu_sum is None else triu_sum + p
            pred_triu = triu_sum / len(models)
            pred_tgcn = triu_to_matrix(pred_triu, n)

            pred_rw   = rolling_corr(hist_base, METHOD_WINDOW).values
            pred_ewma = ewma_corr(hist_base, METHOD_WINDOW).values
            pred_lw   = ledoit_wolf_corr(hist_base, METHOD_WINDOW).values
            pred_pers = persistence_corr(hist_base, PERSISTENCE_WINDOW).values

            future = period.iloc[i + 1 : i + 1 + horizon]
            if len(future) < horizon:
                break
            with np.errstate(invalid="ignore", divide="ignore"):
                true = future.corr().values
            true = np.nan_to_num(true, nan=0.0)
            np.fill_diagonal(true, 1.0)

            for name, pred in [
                ("Rolling-60",     pred_rw),
                ("EWMA-60",        pred_ewma),
                ("Ledoit-Wolf",    pred_lw),
                ("Persistence-20", pred_pers),
                (tgcn_method_name, pred_tgcn),
            ]:
                m = per_window_metrics(pred, true, base)
                rows.append({"date": anchor, "method": name, **m})
    return rows


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, h: int):
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[~np.isnan(d)]
    T = len(d)
    if T < 5:
        return np.nan, np.nan
    dbar = d.mean()
    L = max(h - 1, int(np.floor(4 * (T / 100) ** (2 / 9))))
    g0 = np.mean((d - dbar) ** 2)
    lrv = g0
    for k in range(1, L + 1):
        gk = np.mean((d[k:] - dbar) * (d[:-k] - dbar))
        lrv += 2 * (1 - k / (L + 1)) * gk
    if lrv <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(lrv / T)
    corr = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_c = corr * dm
    p = 2 * (1 - student_t.cdf(np.abs(dm_c), df=T - 1))
    return float(dm_c), float(p)


METRICS = [
    ("mae_big_shift", "MAE на парах с большим истинным сдвигом", "lower"),
    ("hit_rate_sign", "Hit rate знака изменения корреляции",                  "higher"),
    ("max_pair_err",  "Max-pair error (worst-case по парам)",                "lower"),
    ("p95_pair_err",  "P95-pair error (квантиль 95% по парам)",              "lower"),
    ("p99_pair_err",  "P99-pair error (квантиль 99% по парам)",              "lower"),
    ("lambda1_err",   "Top-1 eigenvalue error (market mode magnitude)",      "lower"),
    ("evec1_cossim",  "Top-1 eigenvector cos-sim (market mode direction)",   "higher"),
    ("mae_off",       "MAE на off-diag (контроль)",                          "lower"),
]


def print_summary(df: pd.DataFrame, horizon: int, tgcn_method: str):
    methods = ["Rolling-60", "EWMA-60", "Ledoit-Wolf", "Persistence-20", tgcn_method]
    tgcn = tgcn_method

    print("\n" + "=" * 90)
    print(f"  horizon = {horizon}, TGCN = {tgcn}")
    print("=" * 90)

    for regime in ["calm", "stress"]:
        sub = df[df.regime == regime]
        if sub.empty:
            continue
        print(f"\n  {regime.upper()} {sub.date.nunique()} окон")

        for key, name, direction in METRICS:
            print(f"\n {name} лучше = {direction}")
            print(f" {'Метод':<14} {'mean':>10} {'median':>10} {'rank':>5}")

            means = {}
            for m in methods:
                vals = sub[sub.method == m][key].dropna()
                if len(vals):
                    means[m] = (float(vals.mean()), float(vals.median()))
            sorted_ = sorted(means.items(), key=lambda kv: kv[1][0],
                             reverse=(direction == "higher"))
            ranks = {m: i + 1 for i, (m, _) in enumerate(sorted_)}

            for m in methods:
                if m not in means:
                    continue
                mu, med = means[m]
                r = ranks[m]
                star = "  ★" if r == 1 else (" TGCN" if m == tgcn else "")
                print(f"  {m:<14} {mu:>10.4f} {med:>10.4f} {r:>5}{star}")

            if direction == "lower":
                tgcn_loss = sub[sub.method == tgcn].set_index("date")[key]
            else:
                tgcn_loss = -sub[sub.method == tgcn].set_index("date")[key]

            for m in methods:
                if m == tgcn:
                    continue
                if direction == "lower":
                    b_loss = sub[sub.method == m].set_index("date")[key]
                else:
                    b_loss = -sub[sub.method == m].set_index("date")[key]

                pair = pd.concat([b_loss.rename("b"),
                                  tgcn_loss.rename("t")], axis=1).dropna()
                if len(pair) < 10:
                    continue
                dm, p = dm_test(pair.b.values, pair.t.values, h=horizon)
                if np.isnan(dm):
                    continue
                verdict = "tgcn лучше" if dm > 0 else "baseline лучше"
                sig = "***" if p < 0.01 else ("**" if p < 0.05 else
                                              ("*" if p < 0.10 else ""))
                print(f" dm vs {m:<12} dm={dm:+6.2f}  p={p:6.3f}  "
                      f"{verdict:<16} {sig}")


HEAD_SUFFIX = {"tanh": "", "fisher_z": "_fz", "scaled_tanh": "_st",
               "log_cholesky": "_lc"}


def resolve_ckpt(horizon: int, seed: int, head: str = "tanh") -> Path:
    parts = [f"_s{seed}"] if seed != 42 else []
    h_suf = HEAD_SUFFIX[head]
    if h_suf:
        parts.append(h_suf)
    suf = "".join(parts)
    return CKPT_DIR / f"best_model_h{horizon}{suf}.pt"


def main(horizon: int, seeds: list[int], head: str = "tanh"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensemble = len(seeds) > 1
    print(f"horizon ={horizon}, head = {head}")
    print(f"режим: {'ENSEMBLE ' + str(len(seeds)) + ' моделей' if ensemble else 'single seed'}")

    returns = pd.read_csv(DATA_DIR / "returns.csv",
                          index_col=0, parse_dates=True)
    n = returns.shape[1]

    models = []
    for s in seeds:
        ckpt = resolve_ckpt(horizon, s, head)
        if not ckpt.exists():
            raise FileNotFoundError(f"Нет чекпойнта {ckpt}")
        m = TGCN(num_nodes=n, in_features=1,
                 gcn_hidden=GCN_HIDDEN, gru_hidden=GRU_HIDDEN,
                 head_activation=head)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        m = m.to(device)
        models.append(m)
        print(f"  loaded: {ckpt.name}")

    print(f"параметров: {sum(p.numel() for p in models[0].parameters()):,}\n")

    head_method_suf = {"tanh": "", "fisher_z": "-fz", "scaled_tanh": "-st",
                       "log_cholesky": "-lc"}[head]
    head_file_suf   = HEAD_SUFFIX[head]
    if ensemble:
        method_name = f"TGCN-h{horizon}-ens{head_method_suf}"
        out_suffix  = f"_ens{head_file_suf}"
    else:
        method_name = f"TGCN-h{horizon}{head_method_suf}"
        out_suffix  = head_file_suf

    all_rows = []
    for regime, (start, end) in PERIODS.items():
        print(f"walk forward {regime} ({start} → {end})...", end=" ", flush=True)
        rows = walkforward_all(returns, start, end, models, device,
                               horizon, method_name)
        for r in rows:
            r["regime"] = regime
        all_rows.extend(rows)
        n_windows = len({r["date"] for r in rows})
        print(f"{n_windows} окон, {len(rows)} записей")

    df = pd.DataFrame(all_rows)
    out = DATA_DIR / f"alt_metrics_h{horizon}{out_suffix}.csv"
    df.to_csv(out, index=False)
    print(f"\n {out}")

    print_summary(df, horizon, method_name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--seeds",   type=str, default=None)
    p.add_argument("--head",    type=str, default="tanh",
                   choices=["tanh", "fisher_z", "scaled_tanh", "log_cholesky"])
    args = p.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")] if args.seeds else [42]
    main(args.horizon, seeds, args.head)