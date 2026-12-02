"""Neo4j loading and Cypher-based shared-entity anomaly detection."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd


CONSTRAINTS = (
    "CREATE CONSTRAINT claim_id IF NOT EXISTS FOR (n:Claim) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT customer_id IF NOT EXISTS FOR (n:Customer) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT contact_id IF NOT EXISTS FOR (n:Contact) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT vehicle_id IF NOT EXISTS FOR (n:Vehicle) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT branch_id IF NOT EXISTS FOR (n:Branch) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT representative_id IF NOT EXISTS FOR (n:Representative) REQUIRE n.id IS UNIQUE",
)

LOAD_BATCH = """
UNWIND $rows AS row
MERGE (customer:Customer {id: row.customer_id})
MERGE (contact:Contact {id: row.contact_id})
MERGE (vehicle:Vehicle {id: row.vehicle_id})
MERGE (branch:Branch {name: row.branch})
MERGE (claim:Claim {id: row.claim_id})
SET claim.amount = row.claim_amount,
    claim.policy_age_days = row.policy_age_days,
    claim.is_fraud = row.is_fraud,
    claim.claim_date = row.claim_date
MERGE (customer)-[:HAS_CONTACT]->(contact)
MERGE (customer)-[:FILED]->(claim)
MERGE (claim)-[:INVOLVES]->(vehicle)
MERGE (claim)-[:AT_BRANCH]->(branch)
"""

CONTACT_ANOMALIES = """
MATCH (contact:Contact)<-[:HAS_CONTACT]-(customer:Customer)
MATCH (customer)-[:FILED]->(claim:Claim)
MATCH (claim)-[:AT_BRANCH]->(branch:Branch)
WITH contact, count(DISTINCT customer) AS customer_count,
     count(DISTINCT claim) AS claim_count,
     count(DISTINCT branch) AS branch_count
WHERE customer_count > 1 AND (branch_count > 1 OR claim_count >= 3)
RETURN contact.id AS entity_id, customer_count, branch_count, claim_count,
       'shared_contact_across_branches' AS pattern
ORDER BY customer_count DESC, claim_count DESC
"""

VEHICLE_ANOMALIES = """
MATCH (vehicle:Vehicle)<-[:INVOLVES]-(claim:Claim)
MATCH (customer:Customer)-[:FILED]->(claim)
WITH vehicle, count(DISTINCT customer) AS customer_count,
     count(DISTINCT claim) AS claim_count
WHERE customer_count > 1 AND claim_count >= 2
RETURN vehicle.id AS entity_id, customer_count, claim_count,
       'vehicle_shared_by_customers' AS pattern
ORDER BY customer_count DESC, claim_count DESC
"""

REPRESENTATIVE_SUMMARY = """
MATCH (representative:Representative)-[:HANDLED]->(claim:Claim)
WITH representative, count(claim) AS claim_count,
     sum(CASE WHEN claim.is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count
RETURN representative.id AS entity_id, claim_count, fraud_count,
       toFloat(fraud_count) / claim_count AS fraud_rate,
       'labeled_claims_by_representative' AS pattern
ORDER BY fraud_count DESC, fraud_rate DESC, claim_count DESC
"""

CARCLAIMS_BATCH = """
UNWIND $rows AS row
MERGE (representative:Representative {id: row.representative_id})
MERGE (claim:Claim {id: row.claim_id})
SET claim += row.features
SET claim.is_fraud = row.is_fraud,
    claim.source_dataset = 'carclaims'
MERGE (representative)-[:HANDLED]->(claim)
"""


def _create_constraints(session: Any) -> None:
    for statement in CONSTRAINTS:
        session.run(statement).consume()


def load_claims(driver: Any, rows: Iterable[dict], database: str | None = None) -> int:
    """Create graph constraints and load claim rows in bounded batches."""
    with driver.session(database=database) as session:
        _create_constraints(session)

        total = 0
        batch: list[dict] = []
        for row in rows:
            batch.append(row)
            if len(batch) == 500:
                session.run(LOAD_BATCH, rows=batch).consume()
                total += len(batch)
                batch.clear()
        if batch:
            session.run(LOAD_BATCH, rows=batch).consume()
            total += len(batch)
    return total


def load_carclaims(driver: Any, claims: Any, labels: Any, database: str | None = None) -> int:
    """Load real benchmark claim and representative nodes without inventing identities."""
    from insurance_fraud.benchmark import POLICY_COLUMN, REPRESENTATIVE_COLUMN

    rows = []
    for (_, claim), fraud_label in zip(claims.iterrows(), labels, strict=True):
        features = {}
        for column, value in claim.items():
            if column in (POLICY_COLUMN, REPRESENTATIVE_COLUMN, "FraudFound"):
                continue
            if pd.isna(value):
                continue
            if hasattr(value, "item"):
                value = value.item()
            if isinstance(value, float) and not value == value:
                continue
            features[column] = value
        rows.append(
            {
                "claim_id": str(claim[POLICY_COLUMN]),
                "representative_id": str(claim[REPRESENTATIVE_COLUMN]),
                "is_fraud": int(fraud_label),
                "features": features,
            }
        )

    with driver.session(database=database) as session:
        _create_constraints(session)
        total = 0
        for start in range(0, len(rows), 100):
            batch = rows[start : start + 100]
            session.run(CARCLAIMS_BATCH, rows=batch).consume()
            total += len(batch)
    return total


def find_anomalies(driver: Any, database: str | None = None) -> list[dict]:
    """Run available source-specific graph summaries and pattern queries."""
    with driver.session(database=database) as session:
        results = []
        for query in (CONTACT_ANOMALIES, VEHICLE_ANOMALIES, REPRESENTATIVE_SUMMARY):
            results.extend(record.data() for record in session.run(query))
    return results
