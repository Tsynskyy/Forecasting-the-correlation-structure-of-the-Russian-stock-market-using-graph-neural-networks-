import argparse
import pandas as pd
import numpy as np
from pathlib import Path

from baselines import (rolling_corr, ewma_corr, ledoit_wolf_corr,
                       persistence_corr, PERSISTENCE_WINDOW,
                       frobenius_error, mae_off_diagonal)

DATA_DIR = Path(__file__).parent / "data"

METHOD_WINDOW = 60

PERIODS = {
    "2025":      ("2025-01-01", "2025-12-31", "calm"),
    "2026": ("2026-01-01", "2026-12-31", "stress"),
}

METHODS = {
    "Rolling-60":     lambda r: rolling_corr(r,    window=METHOD_WINDOW),
    "EWMA-60":        lambda r: ewma_corr(r,       span=METHOD_WINDOW),
    "Ledoit-Wolf":    lambda r: ledoit_wolf_corr(r, window=METHOD_WINDOW),
    "Persistence-20": lambda r: persistence_corr(r, window=PERSISTENCE_WINDOW),
}


def walkforward(returns: pd.DataFrame, start: str, end: str,
                method_fn, horizon: int,
                hist_window: int = METHOD_WINDOW) -> list[dict]:
    period = returns[(returns.index >= start) & (returns.index <= end)]
    if len(period) < horizon + 1:
        return []

    out = []
    for i in range(len(period) - horizon):
        anchor = period.index[i]
        hist   = returns[returns.index <= anchor].tail(hist_window)
        if len(hist) < hist_window:
            continue

        pred = method_fn(hist)
        future = period.iloc[i + 1 : i + 1 + horizon]
        if len(future) < horizon:
            break
        true_corr = future.corr()

        common    = pred.index.intersection(true_corr.index)
        pred      = pred.loc[common, common]
        true_corr = true_corr.loc[common, common]

        out.append({
            "date": anchor,
            "frob": frobenius_error(pred, true_corr),
            "mae":  mae_off_diagonal(pred, true_corr),
        })
    return out


def aggregate(results: list[dict]) -> dict:
    if not results:
        return {"N": 0, "Frob_mean": np.nan, "Frob_std": np.nan,
                "MAE_mean": np.nan, "MAE_std": np.nan}
    frob = np.array([r["frob"] for r in results])
    mae  = np.array([r["mae"]  for r in results])
    return {
        "N":         len(results),
        "Frob_mean": round(frob.mean(), 4),
        "Frob_std":  round(frob.std(),  4),
        "MAE_mean":  round(mae.mean(),  4),
        "MAE_std":   round(mae.std(),   4),
    }


def print_table(period_name: str, rows: dict):
    print(f"\n  {period_name}")
    print(f"  {'-'*64}")
    print(f"  {'метод':<14} {'N':>4}  "
          f"{'frob mean':>10} {'±std':>8}  {'MAE mean':>10} {'±std':>8}")
    for m, a in rows.items():
        print(f"  {m:<14} {a['N']:>4}  "
              f"{a['frob_mean']:>10.4f} {a['Frob_std']:>8.4f}  "
              f"{a['MAE_mean']:>10.4f} {a['MAE_std']:>8.4f}")


def main(horizon: int):
    returns = pd.read_csv(DATA_DIR / "returns.csv",
                          index_col=0, parse_dates=True)
    print(f"загружено: {returns.shape[0]} дней {returns.shape[1]} акций")
    print(f"baseline window = {METHOD_WINDOW}, horizon = {horizon}")

    for period_name, (start, end, tag) in PERIODS.items():
        print(f"\n=== {period_name}  ({start} {end})")

        per_window = []
        rows = {}
        for name, fn in METHODS.items():
            print(f"  {name} ", end="", flush=True)
            res = walkforward(returns, start, end, fn, horizon=horizon)
            for r in res:
                per_window.append({**r, "method": name})
            rows[name] = aggregate(res)
            print(f"  {len(res)} окон")

        out_file = f"baseline_{tag}_h{horizon}.csv"
        if per_window:
            df = pd.DataFrame(per_window)
            df.to_csv(DATA_DIR / out_file, index=False)
            print(f"  data/{out_file}")
        print_table(period_name, rows)

    print("\n" + "=" * 64)
    print(f"  horizon={horizon}: ")
    print("=" * 64)

    calm_csv   = DATA_DIR / f"baseline_calm_h{horizon}.csv"
    stress_csv = DATA_DIR / f"baseline_stress_h{horizon}.csv"
    if calm_csv.exists() and stress_csv.exists():
        calm   = pd.read_csv(calm_csv)
        stress = pd.read_csv(stress_csv)
        print(f"\n  {'метод':<14} {'MAE calm':>10} {'MAE stress':>12} "
              f"{'Δ':>8} {'Δ %':>8}")
        for m in METHODS:
            c = calm[calm.method == m]["mae"].mean()
            s = stress[stress.method == m]["mae"].mean()
            delta = s - c
            pct = 100 * delta / c if c else np.nan
            print(f"  {m:<14} {c:>10.4f} {s:>12.4f} "
                  f"{delta:>+8.4f} {pct:>+7.1f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=5)
    args = p.parse_args()
    main(horizon=args.horizon)