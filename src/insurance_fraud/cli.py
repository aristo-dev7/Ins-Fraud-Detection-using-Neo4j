"""Command-line entry point for the synthetic demo and optional Neo4j integration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from insurance_fraud.analysis import add_graph_features, analyze_communities, evaluate_model
from insurance_fraud.benchmark import read_carclaims, run_benchmark
from insurance_fraud.data import generate_claims
from insurance_fraud.sql_store import write_claims


def run_demo(records: int, output_dir: Path, seed: int) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    claims = generate_claims(records=records, seed=seed)
    enriched = add_graph_features(claims)
    predictions, metrics = evaluate_model(claims, seed=seed)
    communities = analyze_communities(claims)
    sql_patterns = write_claims(output_dir / "claims.sqlite", claims)

    claims.to_csv(output_dir / "claims.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    communities.to_csv(output_dir / "communities.csv", index=False)
    sql_patterns.to_csv(output_dir / "sql_patterns.csv", index=False)
    summary = {
        "dataset": "synthetic",
        "records": len(claims),
        "fraud_labels": int(claims["is_fraud"].sum()),
        "held_out_metrics": metrics,
        "graph_summary": {
            "customer_nodes": int(claims["customer_id"].nunique()),
            "shared_contact_claims": int((enriched["contact_customer_count"] > 1).sum()),
            "cross_branch_shared_contact_claims": int(enriched["cross_branch_contact"].sum()),
            "high_risk_communities": int(communities["high_risk"].sum()),
        },
        "sql_shared_contact_patterns": len(sql_patterns),
        "output_directory": str(output_dir),
        "note": "Metrics are measured on generated synthetic data, not production insurance data.",
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_neo4j_load(csv_path: Path) -> int:
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError("Neo4j driver is missing; install the environment.yml dependencies.") from exc

    load_dotenv()
    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")
    database = os.getenv("NEO4J_DATABASE")
    if not uri or not username or not password:
        raise RuntimeError("Set NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD in the environment.")

    from insurance_fraud.neo4j_store import load_carclaims, load_claims

    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        driver.verify_connectivity()
        columns = pd.read_csv(csv_path, nrows=0).columns
        if "FraudFound" in columns:
            claims, labels = read_carclaims(csv_path)
            return load_carclaims(driver, claims, labels, database=database)
        rows = pd.read_csv(csv_path).to_dict(orient="records")
        return load_claims(driver, rows, database=database)


def run_neo4j_analyze() -> list[dict]:
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError("Neo4j driver is missing; install the environment.yml dependencies.") from exc

    load_dotenv()
    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")
    database = os.getenv("NEO4J_DATABASE")
    if not uri or not username or not password:
        raise RuntimeError("Set NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD in the environment.")

    from insurance_fraud.neo4j_store import find_anomalies

    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        driver.verify_connectivity()
        return find_anomalies(driver, database=database)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Insurance fraud analysis with synthetic and public benchmark data."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Generate data and run the offline analysis.")
    demo.add_argument("--records", type=int, default=10_000)
    demo.add_argument("--output", type=Path, default=Path("data/output"))
    demo.add_argument("--seed", type=int, default=42)

    benchmark = commands.add_parser(
        "benchmark", help="Evaluate a labeled carclaims CSV on a stratified holdout."
    )
    benchmark.add_argument("csv", type=Path)
    benchmark.add_argument("--output", type=Path, default=Path("data/carclaims-output"))
    benchmark.add_argument("--seed", type=int, default=42)

    load = commands.add_parser("neo4j-load", help="Load a claims CSV into Neo4j.")
    load.add_argument("csv", type=Path)
    commands.add_parser("neo4j-analyze", help="Run Cypher anomaly queries against Neo4j.")

    args = parser.parse_args()
    if args.command == "demo":
        print(json.dumps(run_demo(args.records, args.output, args.seed), indent=2))
    elif args.command == "benchmark":
        print(json.dumps(run_benchmark(args.csv, args.output, args.seed), indent=2))
    elif args.command == "neo4j-load":
        count = run_neo4j_load(args.csv)
        print(f"Loaded {count} claim records into Neo4j.")
    else:
        print(json.dumps(run_neo4j_analyze(), indent=2))
