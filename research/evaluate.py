import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests
from arch.bootstrap import MCS, StationaryBootstrap

from baselines import frobenius_error, mae_off_diagonal
from dataset    import build_edge_index, triu_to_matrix
from model.tgcn import TGCN

WINDOW     = 20
TOP_K      = 8
MIN_CORR   = 0.2
GCN_HIDDEN = 32
GRU_HIDDEN = 64

ALPHA_MCS  = 0.10
MCS_REPS   = 10000 
SEED       = 42

PERIODS = {
    "2025":      ("2025-01-01", "2025-12-31", "calm"),
    "2026": ("2026-01-01", "2026-12-31", "stress"),
}

DATA_DIR = Path(__file__).parent / "data"
CKPT_DIR = Path(__file__).parent / "checkpoints"


HEAD_SUFFIX = {"tanh": "", "fisher_z": "_fz", "scaled_tanh": "_st",
               "log_cholesky": "_lc"}


def resolve_ckpt(horizon: int, seed: int, head: str = "tanh") -> Path:
    parts = [f"_s{seed}"] if seed != 42 else []
    h_suf = HEAD_SUFFIX[head]
    if h_suf:
        parts.append(h_suf)
    suf = "".join(parts)
    return CKPT_DIR / f"best_model_h{horizon}{suf}.pt"

def walkforward_tgcn(returns: pd.DataFrame, start: str, end: str,
                     models: list, device, horizon: int) -> list[dict]:

    period = returns[(returns.index >= start) & (returns.index <= end)]
    n = returns.shape[1]
    cols = returns.columns.tolist()

    if len(period) < horizon + 1:
        return []

    for m in models:
        m.eval()

    out = []
    with torch.no_grad():
        for i in range(len(period) - horizon):
            anchor = period.index[i]
            hist = returns[returns.index <= anchor].tail(WINDOW)
            if len(hist) < WINDOW:
                continue

            x_raw = hist.values.astype(np.float32)
            x = torch.tensor(x_raw.T[:, :, np.newaxis]).unsqueeze(0).to(device)

            with np.errstate(invalid="ignore", divide="ignore"):
                corr_in = np.corrcoef(x_raw.T)
            corr_in = np.nan_to_num(corr_in, nan=0.0)
            ei, ew = build_edge_index(corr_in, TOP_K, MIN_CORR)
            ei, ew = ei.to(device), ew.to(device)

            triu_sum = None
            for model in models:
                p = model(x, ei, ew).cpu().numpy()[0]
                triu_sum = p if triu_sum is None else triu_sum + p
            pred_triu = triu_sum / len(models)

            pred_full = triu_to_matrix(pred_triu, n)
            pred_df   = pd.DataFrame(pred_full, index=cols, columns=cols)

            future = period.iloc[i + 1 : i + 1 + horizon]
            if len(future) < horizon:
                break
            with np.errstate(invalid="ignore", divide="ignore"):
                true_corr = future.corr()
            true_df = pd.DataFrame(true_corr.values, index=cols, columns=cols)

            out.append({
                "date": anchor,
                "frob": frobenius_error(pred_df, true_df),
                "mae":  mae_off_diagonal(pred_df, true_df),
            })
    return out


def aggregate(results: list[dict]) -> dict:
    if not results:
        return {"N": 0, "frob_mean": np.nan, "mae_mean": np.nan}
    f = np.array([r["frob"] for r in results])
    m = np.array([r["mae"]  for r in results])
    return {"N": len(results),
            "frob_mean": float(f.mean()), "frob_std": float(f.std()),
            "mae_mean":  float(m.mean()), "mae_std":  float(m.std())}


def print_period_table(period_name: str, baselines_df: pd.DataFrame,
                       tgcn_agg: dict, horizon: int):
    print(f"\n  {period_name}")
    print(f"  {'-'*58}")
    print(f"  {'метод':<14} {'N':>4}  {'frob mean':>10}  {'MAE mean':>10}")
    for m in ["Rolling-60", "EWMA-60", "Ledoit-Wolf", "Persistence-20"]:
        sub = baselines_df[baselines_df.method == m]
        if not sub.empty:
            print(f"  {m:<14} {len(sub):>4}  "
                  f"{sub.frob.mean():>10.4f}  {sub.mae.mean():>10.4f}")
    if tgcn_agg["N"] > 0:
        print(f" {f'TGCN h={horizon}':<14} {tgcn_agg['N']:>4}  "
              f"{tgcn_agg['frob_mean']:>10.4f}  {tgcn_agg['mae_mean']:>10.4f}")

def dm_test_hln(loss1: np.ndarray, loss2: np.ndarray, h: int):
    d = np.asarray(loss1, dtype=float) - np.asarray(loss2, dtype=float)
    d = d[~np.isnan(d)]
    T = len(d)
    if T < 5:
        return np.nan, np.nan

    dbar = d.mean()
    L = max(h - 1, int(np.floor(4 * (T / 100) ** (2 / 9))))

    gamma0 = np.mean((d - dbar) ** 2)
    lrv = gamma0
    for k in range(1, L + 1):
        gk = np.mean((d[k:] - dbar) * (d[:-k] - dbar))
        lrv += 2 * (1 - k / (L + 1)) * gk

    if lrv <= 0:
        return np.nan, np.nan

    dm = dbar / np.sqrt(lrv / T)
    correction = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_corr = correction * dm
    pval = 2 * (1 - student_t.cdf(np.abs(dm_corr), df=T - 1))
    return dm_corr, pval

def run_stat_tests(losses_df: pd.DataFrame, horizon: int, period_name: str):
    T = len(losses_df)
    tgcn_col = [c for c in losses_df.columns if "TGCN" in c][0]
    baseline_cols = [c for c in losses_df.columns if c != tgcn_col]

    print(f"\n  {period_name}")
    print(f"  {'-' * 70}")
    print(f" loss: frobenius, T = {T}, horizon = {horizon}")

    print(f"\n  pairwise DM тесты")
    print(f"  {'baseline':<14} {'DM stat':>8}  {'p raw':>8}  {'p (holm)':>10}  {'знак':>20}  {'sig':>5}")

    pvals_raw = []
    rows = []
    for b in baseline_cols:
        dm, p = dm_test_hln(losses_df[b].values, losses_df[tgcn_col].values, h=horizon)
        pvals_raw.append(p)
        if np.isnan(dm):
            verdict = "?"
        elif dm > 0:
            verdict = "tgcn лучше baseline"
        else:
            verdict = "baseline лучше tgcn"
        rows.append((b, dm, p, verdict))

    valid_mask = np.array([not np.isnan(p) for p in pvals_raw])
    p_holm_full = np.full(len(pvals_raw), np.nan)
    if valid_mask.any():
        valid_pvals = [pvals_raw[i] for i in range(len(pvals_raw)) if valid_mask[i]]
        _, p_holm_arr, _, _ = multipletests(valid_pvals, alpha=0.05, method='holm')
        j = 0
        for i in range(len(pvals_raw)):
            if valid_mask[i]:
                p_holm_full[i] = p_holm_arr[j]
                j += 1

    for (b, dm, p, verdict), ph in zip(rows, p_holm_full):
        if np.isnan(ph):
            sig = "—"
        elif ph < 0.01:
            sig = "***"
        elif ph < 0.05:
            sig = "**"
        elif ph < 0.10:
            sig = "*"
        else:
            sig = ""
        dm_s = " nan" if np.isnan(dm) else f"{dm:>+8.2f}"
        p_s  = " nan" if np.isnan(p)  else f"{p:>8.4f}"
        ph_s = " nan" if np.isnan(ph) else f"{ph:>10.4f}"
        print(f" {b:<14} {dm_s}  {p_s}  {ph_s}  {verdict:<20}  {sig:>5}")

    print(f"\n MCS a={ALPHA_MCS}")

    block_size = max(10, int(T ** (1 / 3)))
    try:
        mcs = MCS(
            losses_df,
            size=ALPHA_MCS,
            reps=MCS_REPS,
            block_size=block_size,
            method='R',
            bootstrap='stationary',
            seed=SEED,
        )
        mcs.compute()

        pv_obj = mcs.pvalues
        if isinstance(pv_obj, pd.DataFrame):
            pv_series = pv_obj.iloc[:, 0]
        elif isinstance(pv_obj, pd.Series):
            pv_series = pv_obj
        else:
            pv_series = pd.Series(np.asarray(pv_obj).flatten(),
                                  index=losses_df.columns)

        inc_raw = list(mcs.included)
        if inc_raw and isinstance(inc_raw[0], str):
            included_names = inc_raw
        elif inc_raw:
            included_names = [losses_df.columns[i] for i in inc_raw]
        else:
            included_names = []

        print(f"\n  {'метод':<14} {'MCS p-value':>14}  {'in MCS':>10}")
        for name in losses_df.columns:
            if name in pv_series.index:
                p_mcs = float(pv_series.loc[name])
            else:
                pos = list(losses_df.columns).index(name)
                p_mcs = float(pv_series.iloc[pos])
            in_str = "yes" if name in included_names else "no"
            print(f"  {name:<14} {p_mcs:>14.4f}  {in_str:>10}")

        n_in = len(included_names)
        n_total = len(losses_df.columns)
        print(f"\n M_{{{1-ALPHA_MCS:.2f}}}:  {n_in}/{n_total} моделей "
              f"{', '.join(included_names)}")
        if tgcn_col in included_names:
            print(f" tgcn входит в MCS")
        else:
            print(f" tgcn не входит в MCS")
    except Exception as e:
        import traceback
        print(f" MCS ошибка: {type(e).__name__}: {e}")
        traceback.print_exc()


def run_robustness_test(horizon: int, n_boot: int = 5000,
                        ensemble: bool = False, head: str = "tanh"):

    print("\n" + "=" * 70)
    print(f"  проверка устойчивости horizon={horizon}")
    print(f"  psb, n_boot={n_boot}")
    print("=" * 70)

    calm_df   = build_losses_df(horizon, "calm",   metric="mae", ensemble=ensemble, head=head)
    stress_df = build_losses_df(horizon, "stress", metric="mae", ensemble=ensemble, head=head)
    if calm_df is None or stress_df is None:
        print(" нет csv с ошибками")
        return

    T_c, T_s = len(calm_df), len(stress_df)
    block_c = max(5, int(T_c ** (1 / 3)))
    block_s = max(5, int(T_s ** (1 / 3)))

    tgcn_col = [c for c in calm_df.columns if "TGCN" in c][0]
    baseline_cols = [c for c in calm_df.columns if c != tgcn_col]

    delta_obs = stress_df.mean() - calm_df.mean()
    print(f"\n delta MAE:")
    for col in [tgcn_col] + baseline_cols:
        print(f"    {col:<14}: {delta_obs[col]:+.5f}")

    bs_c = StationaryBootstrap(block_c, np.arange(T_c), seed=SEED)
    bs_s = StationaryBootstrap(block_s, np.arange(T_s), seed=SEED + 1)

    print(f"\n bootstrap: {n_boot}, block_calm={block_c}, block_stress={block_s}")

    boot_diffs = {b: [] for b in baseline_cols}

    c_iter = bs_c.bootstrap(n_boot)
    s_iter = bs_s.bootstrap(n_boot)
    for (c_args, _), (s_args, _) in zip(c_iter, s_iter):
        idx_c = c_args[0]
        idx_s = s_args[0]
        c_sample = calm_df.iloc[idx_c]
        s_sample = stress_df.iloc[idx_s]
        tgcn_delta = s_sample[tgcn_col].mean() - c_sample[tgcn_col].mean()
        for b in baseline_cols:
            b_delta = s_sample[b].mean() - c_sample[b].mean()
            boot_diffs[b].append(tgcn_delta - b_delta)

    print(f"\n  delta_diff")
    print(f"  tgcn устойчивее")
    print(f"\n  {'baseline':<14} {'delta diff obs':>11}  {'95% CI':>26}  {'p (1-side)':>11}  {'sig':>5}")

    for b in baseline_cols:
        arr = np.array(boot_diffs[b])
        diff_obs = float(delta_obs[tgcn_col] - delta_obs[b])
        ci_low  = float(np.percentile(arr, 2.5))
        ci_high = float(np.percentile(arr, 97.5))
        p_one = float((arr >= 0).mean())
        if p_one < 0.01:   sig = "***"
        elif p_one < 0.05: sig = "**"
        elif p_one < 0.10: sig = "*"
        else:              sig = ""
        ci_str = f"[{ci_low:+.5f}, {ci_high:+.5f}]"
        print(f"  {b:<14} {diff_obs:>+11.5f}  {ci_str:>26}  {p_one:>11.4f}  {sig:>5}")

    print(f" ")


def build_losses_df(horizon: int, tag: str, metric: str = "frob_sq",
                    ensemble: bool = False, head: str = "tanh") -> pd.DataFrame | None:
    head_file_suf = {"tanh": "", "fisher_z": "_fz", "scaled_tanh": "_st",
                     "log_cholesky": "_lc"}[head]
    bcsv = DATA_DIR / f"baseline_{tag}_h{horizon}.csv"
    if ensemble:
        tcsv = DATA_DIR / f"tgcn_{tag}_h{horizon}_ens{head_file_suf}.csv"
    else:
        tcsv = DATA_DIR / f"tgcn_{tag}_h{horizon}{head_file_suf}.csv"
    if not (bcsv.exists() and tcsv.exists()):
        return None

    if metric == "frob_sq":
        col, transform = "frob", lambda x: x ** 2
    elif metric == "mae":
        col, transform = "mae", lambda x: x
    elif metric == "frob":
        col, transform = "frob", lambda x: x
    else:
        raise ValueError(f"unknown metric: {metric}")

    bdf = pd.read_csv(bcsv, parse_dates=['date'])
    tdf = pd.read_csv(tcsv, parse_dates=['date'])

    bpivot = bdf.pivot(index='date', columns='method', values=col)
    bpivot.columns.name = None
    tpivot = tdf.pivot(index='date', columns='method', values=col)
    tpivot.columns.name = None

    aligned = bpivot.join(tpivot, how='inner')
    tgcn_cols = [c for c in aligned.columns if "TGCN" in c]
    order = ['Rolling-60', 'EWMA-60', 'Ledoit-Wolf', 'Persistence-20'] + tgcn_cols
    order = [c for c in order if c in aligned.columns]
    aligned = aligned[order]

    return transform(aligned)


def main(horizon: int, ckpt_paths: list[str], head: str = "tanh"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensemble = len(ckpt_paths) > 1
    print(f"horizon: {horizon}")
    print(f"head: {head}")
    print(f"режим: {'ENSEMBLE (' + str(len(ckpt_paths)) if ensemble else 'single model'}")
    for p in ckpt_paths:
        print(f"  ckpt: {p}")
        if not Path(p).exists():
            raise FileNotFoundError(f"чекпойнт не найден: {p}")

    returns = pd.read_csv(DATA_DIR / "returns.csv",
                          index_col=0, parse_dates=True)
    n_stocks = returns.shape[1]

    models = []
    for p in ckpt_paths:
        m = TGCN(num_nodes=n_stocks, in_features=1,
                 gcn_hidden=GCN_HIDDEN, gru_hidden=GRU_HIDDEN,
                 head_activation=head)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m = m.to(device)
        models.append(m)
    n_params = sum(p.numel() for p in models[0].parameters())
    print(f"\nпараметров: {n_params:,}\n")

    head_method_suf = {"tanh": "", "fisher_z": "-fz", "scaled_tanh": "-st",
                       "log_cholesky": "-lc"}[head]
    head_file_suf   = {"tanh": "", "fisher_z": "_fz", "scaled_tanh": "_st",
                       "log_cholesky": "_lc"}[head]
    if ensemble:
        method_name = f"TGCN-h{horizon}-ens{head_method_suf}"
        out_suffix  = f"_ens{head_file_suf}"
    else:
        method_name = f"TGCN-h{horizon}{head_method_suf}"
        out_suffix  = head_file_suf

    tgcn_results = {}
    for period_name, (start, end, tag) in PERIODS.items():
        print(f"=TGCN на {period_name} ({start} → {end})=")
        print(f"  walk-forward...", end="", flush=True)
        res = walkforward_tgcn(returns, start, end, models, device, horizon)
        print(f"  {len(res)} окон")
        df = pd.DataFrame([{**r, "method": method_name} for r in res])
        out_csv = DATA_DIR / f"tgcn_{tag}_h{horizon}{out_suffix}.csv"
        df.to_csv(out_csv, index=False)
        print(f"  → {out_csv.relative_to(DATA_DIR.parent)}")
        tgcn_results[period_name] = res

    print("\n" + "=" * 70)
    print(f" horizon={horizon}, "
          f"{'ENSEMBLE' if ensemble else 'single seed'})")
    print("=" * 70)
    for period_name, (_, _, tag) in PERIODS.items():
        bcsv = DATA_DIR / f"baseline_{tag}_h{horizon}.csv"
        if not bcsv.exists():
            print(f"\nнет {bcsv}")
            continue
        bdf = pd.read_csv(bcsv)
        agg = aggregate(tgcn_results[period_name])
        print_period_table(period_name, bdf, agg, horizon)

    print("\n" + "=" * 70)
    print(f"  ухудшение MAE в стресс относительно calm (horizon={horizon})")
    print("=" * 70)
    calm_csv   = DATA_DIR / f"baseline_calm_h{horizon}.csv"
    stress_csv = DATA_DIR / f"baseline_stress_h{horizon}.csv"
    if calm_csv.exists() and stress_csv.exists():
        bc = pd.read_csv(calm_csv)
        bs = pd.read_csv(stress_csv)
        print(f"\n  {'метод':<18} {'MAE calm':>10} {'MAE stress':>12} {'Δ':>8} {'Δ %':>8}")
        for m in ["Rolling-60", "EWMA-60", "Ledoit-Wolf", "Persistence-20"]:
            c = bc[bc.method == m].mae.mean()
            s = bs[bs.method == m].mae.mean()
            d = s - c
            pct = 100 * d / c if c else np.nan
            print(f"  {m:<18} {c:>10.4f} {s:>12.4f} {d:>+8.4f} {pct:>+7.1f}%")
        c_tgcn = aggregate(tgcn_results["2025"])["mae_mean"]
        s_tgcn = aggregate(tgcn_results["2026"])["mae_mean"]
        if not (np.isnan(c_tgcn) or np.isnan(s_tgcn)):
            d = s_tgcn - c_tgcn
            pct = 100 * d / c_tgcn if c_tgcn else np.nan
            print(f"  {method_name:<18} {c_tgcn:>10.4f} {s_tgcn:>12.4f} "
                  f"{d:>+8.4f} {pct:>+7.1f}%")

    print("\n" + "=" * 70)
    print(f" frobenius loss, horizon={horizon}")
    print("=" * 70)
    for period_name, (_, _, tag) in PERIODS.items():
        losses_df = build_losses_df(horizon, tag, ensemble=ensemble, head=head)
        if losses_df is None:
            print(f"\n  {period_name}: нет данных")
            continue
        run_stat_tests(losses_df, horizon, period_name)

    run_robustness_test(horizon, n_boot=5000, ensemble=ensemble, head=head)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--horizon",    type=int, default=5)
    p.add_argument("--seeds",      type=str, default=None)
    p.add_argument("--head",       type=str, default="tanh",
                   choices=["tanh", "fisher_z", "scaled_tanh", "log_cholesky"])
    p.add_argument("--checkpoint", type=str, default=None)
    args = p.parse_args()

    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",")]
        ckpts = [str(resolve_ckpt(args.horizon, s, args.head)) for s in seeds]
    elif args.checkpoint:
        ckpts = [args.checkpoint]
    else:
        ckpts = [str(resolve_ckpt(args.horizon, 42, args.head))]

    main(horizon=args.horizon, ckpt_paths=ckpts, head=args.head)