# Insurance Fraud Detection with Graph Analytics

A Python project for exploring insurance claim fraud with graph analytics and
machine learning. It supports both generated demo claims and the public
`carclaims.csv` benchmark, with SQLite summaries and optional Neo4j ETL/Cypher.

The synthetic dataset is generated locally. The public benchmark is a separate
input and is not included in the repository.

## Features

- Generate reproducible synthetic claims with planted shared-entity fraud rings.
- Evaluate a labeled carclaims CSV (`FraudFound` Yes/No) using a stratified
  holdout and numeric/categorical preprocessing.
- Derive claim-level graph signals from shared contacts, branches, and
  vehicles; analyze connected customer communities.
- Report accuracy, precision, recall, F1, ROC-AUC, average precision, and a
  confusion matrix for the benchmark.
- Store claims in SQLite and use SQL to summarize suspicious shared contacts.
- Optionally load either input into Neo4j and run source-appropriate Cypher
  summaries.

## Requirements and setup

Install Conda or Miniconda, then create and activate the project environment:

```bash
conda env create -f environment.yml
conda activate insurance-fraud
```

The environment installs this repository as an editable package, including
the Neo4j driver and test dependencies.

## Run the offline demo

```bash
python -m insurance_fraud demo
```

This generates 10,000 claims with seed `42`, runs the analysis, and writes
results to `data/output/`. Change the size, seed, or output directory with:

```bash
python -m insurance_fraud demo --records 12000 --seed 7 --output data/my-run
```

The demo creates:

| Output | Description |
| --- | --- |
| `claims.csv` | Generated claim records and synthetic labels |
| `predictions.csv` | Held-out predictions and fraud probabilities |
| `communities.csv` | Connected customer groups and their sizes |
| `sql_patterns.csv` | Suspicious shared-contact groups found by SQL |
| `claims.sqlite` | SQLite database containing the claims table |
| `metrics.json` | Holdout metrics and graph summary |

Generated data and outputs are excluded from Git.

## Use the public carclaims dataset

Place the downloaded CSV in the project root as `carclaims.csv`. The importer
expects the public vehicle-claims format, including `PolicyNumber`,
`RepNumber`, and `FraudFound` columns (`Yes`/`No` labels). The policy number is
used only as a claim identifier and is excluded from model features.

Run the labeled benchmark evaluation:

```bash
python -m insurance_fraud benchmark carclaims.csv
```

By default, the holdout predictions, representative summary, and metrics are
written to `data/carclaims-output/`. Set a different destination or seed with:

```bash
python -m insurance_fraud benchmark carclaims.csv --output data/my-benchmark --seed 7
```

The source dataset does not provide customer IDs, contact details, vehicle
identifiers, or branch identifiers. The importer does **not** invent them.
For Neo4j it creates `Claim` nodes connected to `Representative` nodes using
the actual `RepNumber`; the representative query reports historical labeled
claim counts and rates. A representative having claims associated with fraud
is a review signal, not proof of wrongdoing.

## Neo4j integration

Start a Neo4j instance (local or hosted), then configure its connection
credentials. You can copy `.env.example` to `.env` and update the values, or
export the variables directly:

```text
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-password
NEO4J_DATABASE=neo4j
```

Load the generated claims and query for suspicious graph patterns:

```bash
python -m insurance_fraud neo4j-load data/output/claims.csv
python -m insurance_fraud neo4j-analyze
```

For the public dataset, load its claims instead:

```bash
python -m insurance_fraud neo4j-load carclaims.csv
python -m insurance_fraud neo4j-analyze
```

The loader recognizes the `FraudFound` column. Synthetic data creates claim,
customer, contact, vehicle, and branch nodes; carclaims data creates claim
nodes linked to representatives. The Cypher output includes shared entities
for synthetic data and representative-level labeled claim summaries for
carclaims. These commands write to the configured Neo4j database; the offline
benchmark command does not.

## Tests

```bash
pytest
```

## Interpreting model results

Synthetic results measure only the generated demo data, whose fraud patterns
are deliberately planted and easy to separate. The public carclaims benchmark
has a `FraudFound` target, but the provenance and labeling process should be
reviewed before interpreting its results. Neither dataset establishes
production performance or validates the approximately 89% result in the
project summary. Use representative, authorized data and assess precision,
recall, false-positive rates, and leakage risks before drawing operational
conclusions.

With the included CSV, seed `42`, and the default 25% holdout, one local run
reported 91.1% accuracy, 24.1% precision, and 22.9% recall for the fraud class.
The low fraud recall is important: accuracy alone hides how many labeled fraud
claims the baseline misses. Results can vary with library versions and should
not be treated as operational validation.
