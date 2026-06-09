from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


TARGET_DTES = (2, 5, 10, 21, 30)


def clean_columns(columns: list[str]) -> list[str]:
    return (
        pd.Index(columns)
        .str.strip()
        .str.strip("[]")
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", "_", regex=True)
        .tolist()
    )


def to_numeric(frame: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")


def load_options(raw_csv: Path) -> pd.DataFrame:
    first_row = pd.read_csv(raw_csv, nrows=0)
    first_row.columns = clean_columns(first_row.columns.tolist())
    source_columns = dict(zip(clean_columns(pd.read_csv(raw_csv, nrows=0).columns.tolist()), pd.read_csv(raw_csv, nrows=0).columns.tolist()))

    wanted_clean = [
        "quote_date",
        "underlying_last",
        "expire_date",
        "dte",
        "strike",
        "strike_distance_pct",
        "c_bid",
        "c_ask",
        "c_iv",
        "c_volume",
        "c_delta",
        "c_gamma",
        "p_bid",
        "p_ask",
        "p_iv",
        "p_volume",
        "p_delta",
        "p_gamma",
    ]
    usecols = [source_columns[column] for column in wanted_clean if column in source_columns]
    frame = pd.read_csv(raw_csv, usecols=usecols, low_memory=False)
    frame.columns = clean_columns(frame.columns.tolist())

    frame["quote_date"] = pd.to_datetime(frame["quote_date"], errors="coerce")
    frame["expire_date"] = pd.to_datetime(frame["expire_date"], errors="coerce")
    numeric_columns = [column for column in frame.columns if column not in {"quote_date", "expire_date"}]
    to_numeric(frame, numeric_columns)

    if "dte" not in frame.columns:
        frame["dte"] = (frame["expire_date"] - frame["quote_date"]).dt.days

    critical = ["quote_date", "underlying_last", "dte", "strike", "c_bid", "c_ask", "p_bid", "p_ask"]
    frame = frame.dropna(subset=[column for column in critical if column in frame.columns]).copy()
    valid = (
        (frame["underlying_last"] > 0)
        & (frame["dte"] >= 0)
        & (frame["strike"] > 0)
        & (frame["c_bid"] >= 0)
        & (frame["c_ask"] >= frame["c_bid"])
        & (frame["p_bid"] >= 0)
        & (frame["p_ask"] >= frame["p_bid"])
    )
    frame = frame.loc[valid].copy()

    frame["call_mid"] = (frame["c_bid"] + frame["c_ask"]) / 2.0
    frame["put_mid"] = (frame["p_bid"] + frame["p_ask"]) / 2.0
    frame["straddle_mid"] = frame["call_mid"] + frame["put_mid"]
    frame["straddle_mid_pct_underlying"] = frame["straddle_mid"] / frame["underlying_last"]
    frame["call_spread_pct"] = (frame["c_ask"] - frame["c_bid"]) / frame["call_mid"].replace(0, np.nan)
    frame["put_spread_pct"] = (frame["p_ask"] - frame["p_bid"]) / frame["put_mid"].replace(0, np.nan)
    frame["moneyness"] = frame["underlying_last"] / frame["strike"]
    frame["abs_moneyness_gap"] = (frame["moneyness"] - 1.0).abs()
    if "strike_distance_pct" in frame.columns:
        frame["atm_distance"] = frame["strike_distance_pct"].abs()
    else:
        frame["atm_distance"] = frame["abs_moneyness_gap"]

    frame["c_volume"] = frame.get("c_volume", 0.0).fillna(0.0)
    frame["p_volume"] = frame.get("p_volume", 0.0).fillna(0.0)
    frame["option_volume_total"] = frame["c_volume"] + frame["p_volume"]
    return frame.replace([np.inf, -np.inf], np.nan)


def aggregate_daily(options: pd.DataFrame) -> pd.DataFrame:
    grouped = options.groupby("quote_date", sort=True)
    daily = grouped.agg(
        option_contract_rows=("strike", "size"),
        option_underlying_last=("underlying_last", "median"),
        option_dte_min=("dte", "min"),
        option_dte_max=("dte", "max"),
        option_call_iv_mean=("c_iv", "mean"),
        option_put_iv_mean=("p_iv", "mean"),
        option_call_iv_median=("c_iv", "median"),
        option_put_iv_median=("p_iv", "median"),
        option_call_volume=("c_volume", "sum"),
        option_put_volume=("p_volume", "sum"),
        option_total_volume=("option_volume_total", "sum"),
        option_call_spread_pct_median=("call_spread_pct", "median"),
        option_put_spread_pct_median=("put_spread_pct", "median"),
        option_straddle_mid_pct_mean=("straddle_mid_pct_underlying", "mean"),
        option_straddle_mid_pct_median=("straddle_mid_pct_underlying", "median"),
    )
    daily["option_iv_mean"] = daily[["option_call_iv_mean", "option_put_iv_mean"]].mean(axis=1)
    daily["option_iv_skew_put_minus_call"] = daily["option_put_iv_mean"] - daily["option_call_iv_mean"]
    daily["option_volume_put_call_ratio"] = daily["option_put_volume"] / daily["option_call_volume"].replace(0, np.nan)

    atm_rows = options.sort_values(["quote_date", "atm_distance", "dte"]).groupby("quote_date", sort=True).head(1)
    atm_daily = atm_rows.set_index("quote_date")[
        ["dte", "strike", "straddle_mid", "straddle_mid_pct_underlying", "c_iv", "p_iv", "call_spread_pct", "put_spread_pct"]
    ].rename(
        columns={
            "dte": "option_atm_dte",
            "strike": "option_atm_strike",
            "straddle_mid": "option_atm_straddle_mid",
            "straddle_mid_pct_underlying": "option_atm_straddle_mid_pct",
            "c_iv": "option_atm_call_iv",
            "p_iv": "option_atm_put_iv",
            "call_spread_pct": "option_atm_call_spread_pct",
            "put_spread_pct": "option_atm_put_spread_pct",
        }
    )
    daily = daily.join(atm_daily, how="left")

    for target_dte in TARGET_DTES:
        candidates = options.loc[(options["dte"] - target_dte).abs() <= max(1, round(target_dte * 0.25))].copy()
        if candidates.empty:
            continue
        candidates["target_dte_gap"] = (candidates["dte"] - target_dte).abs()
        nearest = (
            candidates.sort_values(["quote_date", "target_dte_gap", "atm_distance"])
            .groupby("quote_date", sort=True)
            .head(1)
            .set_index("quote_date")
        )
        prefix = f"option_atm_{target_dte}d"
        daily[f"{prefix}_actual_dte"] = nearest["dte"]
        daily[f"{prefix}_straddle_mid_pct"] = nearest["straddle_mid_pct_underlying"]
        daily[f"{prefix}_iv_mean"] = nearest[["c_iv", "p_iv"]].mean(axis=1)
        daily[f"{prefix}_spread_pct_mean"] = nearest[["call_spread_pct", "put_spread_pct"]].mean(axis=1)

    daily = daily.reset_index().rename(columns={"quote_date": "Date"})
    return daily


def merge_with_daily_features(daily_options: pd.DataFrame, base_csv: Path, output_csv: Path) -> pd.DataFrame:
    base = pd.read_csv(base_csv)
    if "Date" not in base.columns:
        raise ValueError(f"{base_csv} must contain a Date column")
    base["Date"] = pd.to_datetime(base["Date"], errors="coerce")
    daily_options["Date"] = pd.to_datetime(daily_options["Date"], errors="coerce")

    merged = base.merge(daily_options, on="Date", how="left")
    option_columns = [column for column in daily_options.columns if column != "Date"]
    merged[option_columns] = merged[option_columns].ffill().fillna(0.0)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_csv, index=False)
    return merged


def write_report(report_path: Path, options: pd.DataFrame, daily: pd.DataFrame, merged: pd.DataFrame) -> None:
    option_columns = [column for column in merged.columns if column.startswith("option_")]
    report = [
        "TSLA OPTIONS RL PREPROCESSING REPORT",
        "",
        f"Clean option-chain rows retained: {len(options):,}",
        f"Daily option feature rows: {len(daily):,}",
        f"Merged RL rows: {len(merged):,}",
        f"Merged RL columns: {len(merged.columns):,}",
        f"Option feature columns added: {len(option_columns):,}",
        "",
        "Date coverage:",
        f"  options: {daily['Date'].min().date()} to {daily['Date'].max().date()}",
        f"  merged:  {pd.to_datetime(merged['Date']).min().date()} to {pd.to_datetime(merged['Date']).max().date()}",
        "",
        "Option feature columns:",
        *[f"  - {column}" for column in option_columns],
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Process TSLA options data into daily RL features.")
    parser.add_argument("--raw-csv", default="tsla_2019_2022.csv")
    parser.add_argument("--base-csv", default="outputs/tesla_merged_features_rl.csv")
    parser.add_argument("--daily-output", default="data/processed/tsla_options_daily_rl_features.csv")
    parser.add_argument("--merged-output", default="outputs/tesla_merged_features_options_rl.csv")
    parser.add_argument("--report", default="data/processed/tsla_options_rl_report.txt")
    args = parser.parse_args()

    raw_csv = Path(args.raw_csv)
    base_csv = Path(args.base_csv)
    daily_output = Path(args.daily_output)
    merged_output = Path(args.merged_output)
    report_path = Path(args.report)

    options = load_options(raw_csv)
    daily = aggregate_daily(options)
    daily_output.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(daily_output, index=False)

    merged = merge_with_daily_features(daily, base_csv, merged_output)
    write_report(report_path, options, daily, merged)

    print(f"Clean option-chain rows retained: {len(options):,}")
    print(f"Daily option features: {daily_output} ({len(daily):,} rows)")
    print(f"Merged RL dataset: {merged_output} ({len(merged):,} rows, {len(merged.columns):,} columns)")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
