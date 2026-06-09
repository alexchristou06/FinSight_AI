import pandas as pd

news = pd.read_csv("tesla_daily_news_features.csv", parse_dates=["date"])
numerical = pd.read_csv("tesla_features.csv", parse_dates=["Date"])

news = news.rename(columns={"date": "Date"})
news = news.drop(columns=["ticker"], errors="ignore")

merged = pd.merge(numerical, news, on="Date", how="inner")
merged = merged.sort_values("Date").reset_index(drop=True)

merged.to_csv("tesla_merged_features.csv", index=False)
print(f"Merged {len(numerical)} numerical rows x {len(news)} news rows -> {len(merged)} merged rows")
print(f"Columns: {list(merged.columns)}")
