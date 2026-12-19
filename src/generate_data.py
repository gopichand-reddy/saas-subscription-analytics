"""Simulate a subscription business: customers, monthly snapshots and an A/B test.

All records are synthetic. Churn depends on billing term, tenure and usage, so the
analysis has real structure to find.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MONTHS = pd.date_range("2024-01-01", "2025-12-01", freq="MS")
PRICES = {"Photo": 12.0, "Video": 25.0, "Suite": 58.0}
CHANNELS = {"Organic": 18.0, "Paid search": 74.0, "Social": 61.0, "Partner": 43.0}


def make_customers(rng, n):
    # An exponent below 1 skews signups toward later months, so acquisition grows.
    start = (len(MONTHS) * rng.random(n) ** 0.8).astype(int)
    channel = rng.choice(list(CHANNELS), n, p=[0.38, 0.27, 0.22, 0.13])
    cac = np.array([CHANNELS[c] for c in channel]) * rng.lognormal(0, 0.25, n)
    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "signup_month": MONTHS[start],
        "channel": channel,
        "region": rng.choice(["Americas", "EMEA", "APAC"], n, p=[0.5, 0.3, 0.2]),
        "billing_term": rng.choice(["Monthly", "Annual"], n, p=[0.62, 0.38]),
        "acquisition_cost": cac.round(2),
        "start_index": start,
        "engagement": rng.gamma(4.0, 3.0, n),
    })


def make_snapshots(rng, customers):
    """One row per customer per active month, simulated month by month."""
    n = len(customers)
    start = customers["start_index"].to_numpy()
    annual = (customers["billing_term"] == "Annual").to_numpy()
    paid_social = customers["channel"].isin(["Paid search", "Social"]).to_numpy()
    engagement = customers["engagement"].to_numpy().copy()
    plans = np.array(list(PRICES))
    prices = np.array(list(PRICES.values()))
    plan = rng.choice(3, n, p=[0.45, 0.33, 0.22])
    active = np.zeros(n, dtype=bool)
    ever_churned = np.zeros(n, dtype=bool)

    frames = []
    for t, month in enumerate(MONTHS):
        returning = ever_churned & ~active & (rng.random(n) < 0.015)
        active |= (start == t) | returning

        engagement *= rng.lognormal(-0.012, 0.16, n)
        sessions = rng.poisson(np.clip(engagement, 0.05, 80))
        features = np.minimum(1 + rng.binomial(9, np.clip(engagement / 45, 0.02, 0.9)), 10)

        move = rng.random(n)
        tenured = active & (start < t)
        plan = np.where(tenured & (move < 0.012), np.minimum(plan + 1, 2), plan)
        plan = np.where(tenured & (move > 0.994), np.maximum(plan - 1, 0), plan)

        frames.append(pd.DataFrame({
            "customer_id": customers["customer_id"].to_numpy()[active],
            "month": month,
            "plan": plans[plan[active]],
            "mrr": prices[plan[active]],
            "sessions": sessions[active],
            "features_used": features[active],
        }))

        tenure = t - start
        logit = (-2.75 - 0.95 * annual + 0.30 * paid_social
                 - 0.085 * (sessions - 10) - 0.13 * (features - 3)
                 - 0.035 * np.clip(tenure, 0, 18))
        leaving = active & (rng.random(n) < 1 / (1 + np.exp(-logit)))
        active &= ~leaving
        ever_churned |= leaving
    return pd.concat(frames, ignore_index=True)


def make_experiment(rng, n=12_000):
    """Trial users randomised 50/50 between the current and a guided onboarding."""
    variant = rng.choice(["control", "guided"], n)
    guided = variant == "guided"
    return pd.DataFrame({
        "trial_id": np.arange(1, n + 1),
        "variant": variant,
        "device": rng.choice(["Desktop", "Mobile"], n, p=[0.68, 0.32]),
        "converted": (rng.random(n) < np.where(guided, 0.142, 0.120)).astype(int),
        "support_tickets": rng.poisson(0.21, n),
    })


def generate(data_dir=DATA_DIR, n_customers=8_000, seed=42):
    rng = np.random.default_rng(seed)
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    customers = make_customers(rng, n_customers)
    snapshots = make_snapshots(rng, customers)
    experiment = make_experiment(rng)
    customers.drop(columns=["start_index", "engagement"]).to_csv(
        data_dir / "customers.csv", index=False)
    snapshots.to_csv(data_dir / "subscription_months.csv", index=False)
    experiment.to_csv(data_dir / "onboarding_experiment.csv", index=False)
    return data_dir


if __name__ == "__main__":
    print(f"Wrote data to {generate()}")
