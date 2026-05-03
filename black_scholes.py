import numpy as np
from scipy.stats import norm


def black_scholes(S0, K, T, r, sigma, option_type="call"):
    """Closed-form Black–Scholes price for European options."""
    if T <= 0 or sigma <= 0:
        return max(S0 - K, 0) if option_type == "call" else max(K - S0, 0)

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return float(S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    elif option_type == "put":
        return float(K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1))
    else:
        raise ValueError("option_type must be 'call' or 'put'")


def compute_greeks(S0, K, T, r, sigma, option_type="call"):
    """Closed-form Black–Scholes Greeks."""
    if T <= 0 or sigma <= 0:
        return {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    pdf_d1 = norm.pdf(d1)

    gamma = pdf_d1 / (S0 * sigma * np.sqrt(T))
    vega = S0 * pdf_d1 * np.sqrt(T) / 100.0  # per 1% vol change

    if option_type == "call":
        delta = norm.cdf(d1)
        theta = (
            -S0 * pdf_d1 * sigma / (2 * np.sqrt(T))
            - r * K * np.exp(-r * T) * norm.cdf(d2)
        ) / 365.0  # per day
        rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100.0
    elif option_type == "put":
        delta = norm.cdf(d1) - 1
        theta = (
            -S0 * pdf_d1 * sigma / (2 * np.sqrt(T))
            + r * K * np.exp(-r * T) * norm.cdf(-d2)
        ) / 365.0
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100.0
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
        "rho": float(rho),
    }