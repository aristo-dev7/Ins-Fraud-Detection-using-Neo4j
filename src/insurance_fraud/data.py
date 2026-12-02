"""Reproducible synthetic insurance claims for local demos and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


CLAIM_COLUMNS = [
    "claim_id",
    "policy_id",
    "customer_id",
    "contact_id",
    "vehicle_id",
    "agent_id",
    "branch",
    "claim_date",
    "claim_amount",
    "policy_age_days",
    "is_fraud",
]


def generate_claims(records: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Create labeled demo claims with planted shared-contact and cross-branch rings."""
    if records < 100:
        raise ValueError("records must be at least 100")

    rng = np.random.default_rng(seed)
    customer_numbers = rng.integers(0, max(100, records * 9 // 10), size=records)
    frame = pd.DataFrame(
        {
            "claim_id": [f"CL-{i:07d}" for i in range(records)],
            "policy_id": [f"POL-{i:07d}" for i in range(records)],
            "customer_id": [f"CUS-{number:07d}" for number in customer_numbers],
            "contact_id": [f"CON-{number:07d}" for number in customer_numbers],
            "vehicle_id": [f"VEH-{number:07d}" for number in rng.integers(0, records, records)],
            "agent_id": [f"AG-{number:04d}" for number in rng.integers(0, 250, records)],
            "branch": rng.choice(["North", "South", "East", "West", "Central"], records),
            "claim_date": pd.Timestamp("2024-01-01")
            + pd.to_timedelta(rng.integers(0, 730, records), unit="D"),
            "claim_amount": np.round(rng.lognormal(mean=8.5, sigma=0.65, size=records), 2),
            "policy_age_days": rng.integers(30, 3650, records),
            "is_fraud": np.zeros(records, dtype=np.int8),
        }
    )

    # Fraud rings reuse contact and vehicle identifiers across customers and branches.
    fraud_count = max(1, round(records * 0.08))
    fraud_indices = rng.choice(records, size=fraud_count, replace=False)
    for ring_number, ring_indices in enumerate(np.array_split(fraud_indices, max(1, fraud_count // 8))):
        if not len(ring_indices):
            continue
        ring_contact = f"RING-CON-{ring_number:04d}"
        ring_vehicle = f"RING-VEH-{ring_number:04d}"
        frame.loc[ring_indices, "contact_id"] = ring_contact
        frame.loc[ring_indices, "vehicle_id"] = ring_vehicle
        frame.loc[ring_indices, "branch"] = rng.choice(
            ["North", "South", "East", "West", "Central"], size=len(ring_indices)
        )
        frame.loc[ring_indices, "policy_age_days"] = rng.integers(1, 80, len(ring_indices))
        frame.loc[ring_indices, "claim_amount"] = np.round(
            rng.lognormal(mean=9.4, sigma=0.45, size=len(ring_indices)), 2
        )
        frame.loc[ring_indices, "is_fraud"] = 1

    frame["claim_date"] = frame["claim_date"].dt.strftime("%Y-%m-%d")
    return frame[CLAIM_COLUMNS]
