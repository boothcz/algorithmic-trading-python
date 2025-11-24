from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf


DATA_DIR = Path("data")
FIGURE_DIR = Path("figures")
CSV_PATH = DATA_DIR / "aapl_daily_2015_2024.csv"
PRICE_FIGURE_PATH = FIGURE_DIR / "aapl_price_check.png"
CUMRET_FIGURE_PATH = FIGURE_DIR / "strategy_cumulative_returns.png"

START_DATE = "2015-01-01"
END_DATE = "2025-01-01"  # yfinance end date is exclusive, so use 2025-01-01 to include all of 2024.
TICKER = "AAPL"


def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def download_and_save_data() -> pd.DataFrame:
    """Download Apple daily data and persist to CSV."""
    print("Downloading price data...")
    data = yf.download(TICKER, start=START_DATE, end=END_DATE, auto_adjust=False, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [col[0] if isinstance(col, tuple) else col for col in data.columns]
    data = data.reset_index()
    data["Ticker"] = TICKER
    ordered_cols = ["Date", "Ticker", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    data = data[ordered_cols]
    data.to_csv(CSV_PATH, index=False)
    print(f"Saved {len(data)} rows to {CSV_PATH}")
    return data


def plot_price_series(data: pd.DataFrame) -> None:
    """Create a quick visualization to sanity-check the downloaded data."""
    plt.style.use("seaborn-v0_8")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(data["Date"], data["Close"], label="Apple Close Price", color="#1f77b4")
    ax.set_title("Apple (AAPL) Daily Close Price: 2015-2024")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price (USD)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PRICE_FIGURE_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved price verification plot to {PRICE_FIGURE_PATH}")


@dataclass
class BacktestResult:
    name: str
    performance: Dict[str, float]
    equity_curve: pd.DataFrame


class BacktestEngine:
    def __init__(self, price_df: pd.DataFrame, initial_capital: float = 1000.0) -> None:
        df = price_df.copy()
        df = df.sort_values("Date")
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
        required_cols = {"Close", "Adj Close"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        self.data = df
        self.initial_capital = initial_capital

    def run(self, strategy_fn: Callable[[pd.DataFrame], pd.Series], name: str) -> BacktestResult:
        signals = strategy_fn(self.data).reindex(self.data.index, fill_value=0.0).clip(lower=0.0, upper=1.0)
        cash = self.initial_capital
        position = 0.0
        prev_value = self.initial_capital
        records: List[Dict[str, float]] = []

        for date, row in self.data.iterrows():
            price = float(row["Adj Close"])
            total_value = cash + position * price

            # Target exposure is a fraction of total equity that should be invested.
            target_exposure = signals.loc[date]
            target_position_value = total_value * target_exposure
            target_shares = target_position_value / price if price > 0 else 0.0

            position = target_shares
            cash = total_value - position * price

            daily_return = 0.0
            if prev_value > 0:
                daily_return = (total_value / prev_value) - 1.0
            prev_value = total_value

            records.append(
                {
                    "Date": date,
                    "TotalValue": total_value,
                    "DailyReturn": daily_return,
                    "Signal": target_exposure,
                }
            )

        equity_df = pd.DataFrame(records).set_index("Date")
        equity_df["CumulativeReturn"] = (1 + equity_df["DailyReturn"]).cumprod() - 1

        performance = self._calculate_performance_metrics(equity_df)
        return BacktestResult(name=name, performance=performance, equity_curve=equity_df)

    def _calculate_performance_metrics(self, equity_df: pd.DataFrame) -> Dict[str, float]:
        total_return = equity_df["TotalValue"].iloc[-1] / self.initial_capital - 1
        daily_returns = equity_df["DailyReturn"].replace([np.inf, -np.inf], np.nan).dropna()
        annual_vol = daily_returns.std() * np.sqrt(252) if not daily_returns.empty else 0.0
        sharpe_like = (
            (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std() > 0 else 0.0
        )

        running_max = equity_df["TotalValue"].cummax()
        drawdown = equity_df["TotalValue"] / running_max - 1
        max_drawdown = drawdown.min()

        return {
            "total_return": total_return,
            "annual_volatility": annual_vol,
            "sharpe_like": sharpe_like,
            "max_drawdown": max_drawdown,
            "final_value": equity_df["TotalValue"].iloc[-1],
        }


def buy_and_hold_strategy(data: pd.DataFrame) -> pd.Series:
    # Always fully invested after the first available day.
    signal = pd.Series(1.0, index=data.index)
    return signal


def do_nothing_strategy(data: pd.DataFrame) -> pd.Series:
    return pd.Series(0.0, index=data.index)


def moving_average_strategy(data: pd.DataFrame, window: int = 20) -> pd.Series:
    ma = data["Adj Close"].rolling(window=window).mean()
    signal = (data["Adj Close"] > ma).astype(float)
    signal = signal.fillna(0.0)
    return signal


def plot_cumulative_returns(results: List[BacktestResult]) -> None:
    plt.style.use("seaborn-v0_8")
    fig, ax = plt.subplots(figsize=(12, 5))
    for res in results:
        ax.plot(res.equity_curve.index, res.equity_curve["CumulativeReturn"], label=res.name)
    ax.set_title("Cumulative Returns: Buy-and-Hold vs Moving Average (2015-2024)")
    ax.set_ylabel("Cumulative Return")
    ax.set_xlabel("Date")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CUMRET_FIGURE_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved cumulative return comparison to {CUMRET_FIGURE_PATH}")


def main() -> None:
    ensure_directories()
    if CSV_PATH.exists():
        price_df = pd.read_csv(CSV_PATH, parse_dates=["Date"])
        print(f"Loaded cached price data from {CSV_PATH}")
    else:
        price_df = download_and_save_data()
    plot_price_series(price_df)

    engine = BacktestEngine(price_df, initial_capital=1000.0)
    results = [
        engine.run(buy_and_hold_strategy, "Buy & Hold"),
        engine.run(do_nothing_strategy, "Stay in Cash"),
        engine.run(moving_average_strategy, "20-day MA"),
    ]

    plot_cumulative_returns([results[0], results[2]])

    metrics_df = pd.DataFrame([r.performance for r in results], index=[r.name for r in results])
    metrics_df = metrics_df[
        ["final_value", "total_return", "annual_volatility", "sharpe_like", "max_drawdown"]
    ]
    print("\nStrategy Metrics:")
    print(metrics_df.to_string(float_format=lambda x: f"{x:0.4f}"))

    metrics_path = DATA_DIR / "strategy_metrics.json"
    metrics_df.to_json(metrics_path, orient="index", indent=2)
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
