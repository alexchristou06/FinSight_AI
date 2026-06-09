from __future__ import annotations

import math


def _norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def black_scholes_call(spot: float, strike: float, volatility: float, time_to_expiry_years: float) -> float:
    if time_to_expiry_years <= 0.0:
        return max(spot - strike, 0.0)
    sigma = max(volatility, 1e-6)
    tau = max(time_to_expiry_years, 1e-9)
    sigma_tau = sigma * math.sqrt(tau)
    d1 = (math.log(max(spot, 1e-12) / max(strike, 1e-12)) + 0.5 * sigma * sigma * tau) / sigma_tau
    d2 = d1 - sigma_tau
    return spot * _norm_cdf(d1) - strike * _norm_cdf(d2)


def black_scholes_put(spot: float, strike: float, volatility: float, time_to_expiry_years: float) -> float:
    if time_to_expiry_years <= 0.0:
        return max(strike - spot, 0.0)
    sigma = max(volatility, 1e-6)
    tau = max(time_to_expiry_years, 1e-9)
    sigma_tau = sigma * math.sqrt(tau)
    d1 = (math.log(max(spot, 1e-12) / max(strike, 1e-12)) + 0.5 * sigma * sigma * tau) / sigma_tau
    d2 = d1 - sigma_tau
    return strike * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def black_scholes_straddle(spot: float, strike: float, volatility: float, time_to_expiry_years: float) -> float:
    if time_to_expiry_years <= 0.0:
        return abs(spot - strike)
    call_price = black_scholes_call(spot, strike, volatility, time_to_expiry_years)
    put_price = black_scholes_put(spot, strike, volatility, time_to_expiry_years)
    return call_price + put_price