import yfinance as yf
import pandas as pd
from datetime import datetime

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "market_data.csv"


def fetch_market_data(ticker, start="2019-01-01",end=None):
    if end is None:
        end = datetime.today().strftime('%Y-%m-%d')

        data = yf.download(
            ticker,
            start=start,
            end=end,
            group_by='ticker',
            auto_adjust=True,
            progress=False
        )

        return data

def save_raw_data(data,path="data/raw/market_data.csv"):
    if isinstance(data.columns, pd.MultiIndex):
        data = data.stack(level=0).reset_index()
        data.rename(columns={"level_1": "Ticker"}, inplace=True)
    data.to_csv(path, index=False)
    print(f"[INFO] Raw market data saved to {path}")

if __name__ == "__main__":
    tickers = ["SPY","AAPL","MSFT","GOOGL","AMZN"]
    data = fetch_market_data(tickers)
    save_raw_data(data,path=DATA_PATH)