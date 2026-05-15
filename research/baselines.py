import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
WINDOW = 60
PERSISTENCE_WINDOW = 20


def rolling_corr(returns: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    return returns.tail(window).corr()


def ewma_corr(returns: pd.DataFrame, span: int = WINDOW) -> pd.DataFrame:
    ewm_cov = returns.ewm(span=span).cov().iloc[-len(returns.columns):]
    std = np.sqrt(np.diag(ewm_cov.values))
    std_outer = np.outer(std, std)
    corr = ewm_cov.values / std_outer
    return pd.DataFrame(corr, index=returns.columns, columns=returns.columns)


def ledoit_wolf_corr(returns: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    data = returns.tail(window).values
    lw = LedoitWolf().fit(data)
    cov = lw.covariance_
    std = np.sqrt(np.diag(cov))
    std_outer = np.outer(std, std)
    corr = cov / std_outer
    np.fill_diagonal(corr, 1.0)
    return pd.DataFrame(corr, index=returns.columns, columns=returns.columns)


def persistence_corr(returns: pd.DataFrame,
                     window: int = PERSISTENCE_WINDOW) -> pd.DataFrame:
    return returns.tail(window).corr()


def frobenius_error(pred: pd.DataFrame, true: pd.DataFrame) -> float:
    diff = pred.values - true.values
    return float(np.sqrt((diff ** 2).sum()))


def mae_off_diagonal(pred: pd.DataFrame, true: pd.DataFrame) -> float:
    mask = ~np.eye(len(pred), dtype=bool)
    return float(np.abs(pred.values[mask] - true.values[mask]).mean())


if __name__ == "__main__":
    returns = pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)
    print(f"загружено: {returns.shape}")

    rw   = rolling_corr(returns)
    ew   = ewma_corr(returns)
    lw   = ledoit_wolf_corr(returns)

    print("\nкорреляция SBER–LKOH:")
    print(f" rolling:     {rw.loc['SBER','LKOH']:.3f}")
    print(f"  ewma:        {ew.loc['SBER','LKOH']:.3f}")
    print(f"  Ledoit-Wolf: {lw.loc['SBER','LKOH']:.3f}")
