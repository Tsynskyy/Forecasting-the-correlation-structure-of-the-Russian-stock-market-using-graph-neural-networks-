from moexalgo import Ticker
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date

START = "2015-01-01"
END   = date.today().isoformat()

TICKERS = [
    "LKOH", "GAZP", "ROSN", "NVTK", "TATN", "SNGS", "TRNFP",
    "GMKN", "CHMF", "NLMK", "MAGN", "ALRS", "RUAL", "PLZL", "MTLR", "RASP",
    "SBER", "VTBR", "MOEX",
    "MGNT",
    "MTSS", "RTKM",
    "PHOR",
    "AFLT", "PIKK", "HYDR", "FEES", "IRAO", "AFKS",
]

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def fetch_ticker(symbol: str) -> pd.Series | None:
    try:
        candles = Ticker(symbol).candles(start=START, end=END, period="1d")
        df = pd.DataFrame(candles)
        if df.empty or "close" not in df.columns:
            print(f" skip {symbol}")
            return None
        df["begin"] = pd.to_datetime(df["begin"])
        print(f" ok {symbol}: {len(df)} дней")
        return df.set_index("begin")["close"].rename(symbol)
    except Exception as e:
        print(f"  err {symbol}: {e}")
        return None


def load_prices() -> pd.DataFrame:
    print(f"загрузка {len(TICKERS)} тикеров ({START} {END})\n")
    series = [s for t in TICKERS if (s := fetch_ticker(t)) is not None]
    prices = pd.concat(series, axis=1).sort_index()

    before = len(prices)
    prices = prices.ffill(limit=2).dropna()
    dropped = before - len(prices)

    print(f"\n итого: {prices.shape[0]} торговых дней × {prices.shape[1]}")
    print(f"период: {prices.index[0].date()} {prices.index[-1].date()}")
    print(f"отброшено: {dropped} дней")
    return prices


if __name__ == "__main__":
    prices = load_prices()
    prices.to_csv(DATA_DIR / "prices.csv")

    returns = np.log(prices / prices.shift(1)).dropna()
    returns.to_csv(DATA_DIR / "returns.csv")
