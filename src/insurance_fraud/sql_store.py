"""SQLite persistence and SQL-based suspicious relationship summaries."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


CONTACT_PATTERN_SQL = """
SELECT contact_id,
       COUNT(DISTINCT customer_id) AS customer_count,
       COUNT(DISTINCT branch) AS branch_count,
       COUNT(*) AS claim_count,
       ROUND(AVG(claim_amount), 2) AS average_claim_amount
FROM claims
GROUP BY contact_id
HAVING COUNT(DISTINCT customer_id) > 1
   AND (COUNT(DISTINCT branch) > 1 OR COUNT(*) >= 3)
ORDER BY customer_count DESC, claim_count DESC
"""


def write_claims(database_path: str | Path, claims: pd.DataFrame) -> pd.DataFrame:
    """Replace the SQLite claims table and return SQL-detected shared-contact patterns."""
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        claims.to_sql("claims", connection, if_exists="replace", index=False)
        connection.execute("CREATE INDEX IF NOT EXISTS idx_claims_contact ON claims(contact_id)")
        connection.execute("CREATE INDEX IF NOT EXISTS idx_claims_vehicle ON claims(vehicle_id)")
        return pd.read_sql_query(CONTACT_PATTERN_SQL, connection)
