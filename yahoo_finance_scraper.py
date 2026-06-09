import yfinance as yf


def fetch_tesla_daily(output_file: str = "TSLA_daily.csv") -> None:
    stock = yf.Ticker("TSLA")
    df = stock.history(period="max", auto_adjust=True)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = df.index.date
    df.index.name = "Date"
    df.columns = ["open", "high", "low", "close", "volume"]

    df.to_csv(output_file)
    print(f"Saved {len(df)} rows to {output_file}")


if __name__ == "__main__":
    fetch_tesla_daily()
