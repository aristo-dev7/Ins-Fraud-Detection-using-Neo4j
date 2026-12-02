"""Graph feature engineering, model evaluation, and community analysis."""

from __future__ import annotations

import networkx as nx
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    "contact_customer_count",
    "contact_branch_count",
    "contact_claim_count",
    "vehicle_claim_count",
    "claim_amount",
    "policy_age_days",
    "cross_branch_contact",
    "new_policy",
]


def add_graph_features(claims: pd.DataFrame) -> pd.DataFrame:
    """Add claim-level indicators derived from shared graph relationships."""
    enriched = claims.copy()
    contact_groups = enriched.groupby("contact_id", sort=False)
    enriched["contact_customer_count"] = contact_groups["customer_id"].transform("nunique")
    enriched["contact_branch_count"] = contact_groups["branch"].transform("nunique")
    enriched["contact_claim_count"] = contact_groups["claim_id"].transform("count")
    enriched["vehicle_claim_count"] = enriched.groupby("vehicle_id", sort=False)[
        "claim_id"
    ].transform("count")
    enriched["cross_branch_contact"] = (
        (enriched["contact_customer_count"] > 1) & (enriched["contact_branch_count"] > 1)
    ).astype("int8")
    enriched["new_policy"] = (enriched["policy_age_days"] < 90).astype("int8")
    return enriched


def evaluate_model(claims: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Evaluate a deterministic classifier and return held-out predictions and metrics."""
    enriched = add_graph_features(claims)
    train, test = train_test_split(
        enriched,
        test_size=0.25,
        random_state=seed,
        stratify=enriched["is_fraud"],
    )
    model = RandomForestClassifier(
        n_estimators=160,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(train[FEATURE_COLUMNS], train["is_fraud"])

    result = test[["claim_id", "is_fraud"]].copy()
    result["fraud_probability"] = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    result["predicted_fraud"] = model.predict(test[FEATURE_COLUMNS]).astype("int8")
    metrics = {
        "accuracy": float(accuracy_score(result["is_fraud"], result["predicted_fraud"])),
        "confusion_matrix": confusion_matrix(
            result["is_fraud"], result["predicted_fraud"], labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            result["is_fraud"],
            result["predicted_fraud"],
            labels=[0, 1],
            target_names=["legitimate", "fraud"],
            output_dict=True,
            zero_division=0,
        ),
        "test_records": int(len(result)),
    }
    return result.sort_values("fraud_probability", ascending=False), metrics


def analyze_communities(claims: pd.DataFrame) -> pd.DataFrame:
    """Find connected customer communities linked by shared contacts or vehicles."""
    graph = nx.Graph()
    graph.add_nodes_from(claims["customer_id"].unique())

    for relationship in ("contact_id", "vehicle_id"):
        for _, group in claims.groupby(relationship, sort=False):
            customers = group["customer_id"].drop_duplicates().tolist()
            if len(customers) > 1:
                root = customers[0]
                graph.add_edges_from((root, customer) for customer in customers[1:])

    communities = []
    for community_id, members in enumerate(
        sorted(nx.connected_components(graph), key=lambda group: (-len(group), min(group)))
    ):
        communities.append(
            {
                "community_id": community_id,
                "customer_count": len(members),
                "claim_count": int(claims["customer_id"].isin(members).sum()),
                "customer_ids": "|".join(sorted(members)),
                "high_risk": len(members) >= 3,
            }
        )
    return pd.DataFrame(communities)
