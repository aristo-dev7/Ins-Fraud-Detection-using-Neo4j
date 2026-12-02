# Insurance Fraud Detection with Neo4j

Explore insurance claim fraud patterns with Python, graph analytics, SQL, and
Neo4j. The project includes a reproducible synthetic-data demo and a workflow
for the labeled public `carclaims.csv` benchmark.

> **Benchmark note:** The public dataset is a learning benchmark, not verified
> production data. Model scores and graph patterns are investigation leads,
> not evidence of wrongdoing or a guarantee of real-world performance.

## What it does

- Evaluates the public vehicle-claims dataset using a stratified holdout and a
  Random Forest baseline.
- Reports accuracy, fraud precision and recall, F1, ROC-AUC, average
  precision, and a confusion matrix.
- Creates synthetic claims to demonstrate shared-contact, shared-vehicle,
  cross-branch, and community analysis.
- Stores claims in SQLite and optionally loads supported claim data into Neo4j
  for Cypher analysis.

## Set up

Install Conda or Miniconda, clone this repository, and create its environment:

```bash
git clone https://github.com/aristo-dev7/Ins-Fraud-Detection-using-Neo4j.git
cd Ins-Fraud-Detection-using-Neo4j
conda env create -f environment.yml
conda activate insurance-fraud
```

## Run with the public dataset

Download the [Vehicle Insurance Fraud Detection dataset from
Kaggle](https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection)
and put its CSV in the repository root as `carclaims.csv`. The importer expects
`PolicyNumber`, `RepNumber`, and `FraudFound` (`Yes`/`No`) columns. The
`PolicyNumber` identifies a claim but is excluded from model features.

Run the evaluation:

```bash
python -m insurance_fraud benchmark carclaims.csv
```

Outputs are written to `data/carclaims-output/`:

| File | Contents |
| --- | --- |
| `metrics.json` | Holdout metrics and dataset summary |
| `predictions.csv` | Fraud probabilities and predictions for holdout claims |
| `representatives.csv` | Labeled claim counts and rates by representative |

The downloaded dataset and generated outputs are intentionally excluded from
Git. Check the dataset's license and terms before use or redistribution.

## Run the synthetic demo

The demo generates 10,000 synthetic claims by default. It does not use or
replace the public dataset.

```bash
python -m insurance_fraud demo
```

Change the record count, random seed, or output location:

```bash
python -m insurance_fraud demo --records 12000 --seed 7 --output data/my-run
```

This writes generated claims, holdout predictions, customer communities, SQL
patterns, a SQLite database, and metrics under `data/output/`.

## Load and query with Neo4j

Use Neo4j Desktop or Aura. For Aura, copy the **Connection URI** and database
name from the database instance's connection details; the Aura project-page
URL is not the driver URI.

Copy `.env.example` to `.env`, then replace the example values with your
database connection details:

```bash
cp .env.example .env
```

Set these values in `.env`:

```env
NEO4J_URI=neo4j+s://<your-instance-id>.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=<your-database-password>
NEO4J_DATABASE=<your-database-name>
```

For local Neo4j Desktop, use the Bolt URI and database name displayed for your
instance (often `bolt://localhost:7687` and `neo4j`). Keep `.env` private; it
is ignored by Git.

Load the public dataset and run the Cypher analysis:

```bash
python -m insurance_fraud neo4j-load carclaims.csv
python -m insurance_fraud neo4j-analyze
```

The public dataset contains claim and representative identifiers, but no
customer, contact, vehicle, or branch identifiers. The loader therefore models
its actual relationships as `Representative` and `Claim` nodes; it does not
invent missing links. The analysis summarizes labeled claims by
representative. For example, inspect the loaded dataset in Neo4j Browser with:

```cypher
MATCH (r:Representative)-[:HANDLED]->(c:Claim)
WHERE c.source_dataset = 'carclaims'
RETURN r.id AS representative,
       count(c) AS claims,
       sum(CASE WHEN c.is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_claims,
       round(100.0 * sum(CASE WHEN c.is_fraud = 1 THEN 1 ELSE 0 END) / count(c), 2)
         AS fraud_rate_pct
ORDER BY fraud_rate_pct DESC;
```

The synthetic CSV can also be loaded with `neo4j-load`; its shared-entity
analysis uses contacts, vehicles, and branches. If both datasets are in the
same Neo4j database, `neo4j-analyze` returns findings from both.

## Example benchmark result

With the downloaded public CSV, seed `42`, and the default 25% holdout, one run
reported:

| Metric | Result |
| --- | ---: |
| Accuracy | 91.1% |
| Fraud precision | 24.1% |
| Fraud recall | 22.9% |
| ROC-AUC | 82.0% |

The dataset has only about 6% fraud-labeled claims, so accuracy alone is
misleading: this baseline misses many fraud-labeled examples. Metrics can vary
with dependency versions and the random seed. The source's provenance and
labeling process should be considered; these results do not validate the
approximately 89% figure from the original project summary or establish
production performance.

## Tests

```bash
pytest
```

## Data and privacy

This repository does not include the downloaded benchmark, generated CSVs,
SQLite files, or Neo4j credentials. Do not commit sensitive insurance data or
database secrets. Use only data you are authorized to process, and review
applicable privacy, licensing, and retention requirements.
