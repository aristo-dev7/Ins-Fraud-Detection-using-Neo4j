import pandas as pd
import pytest

from insurance_fraud.analysis import add_graph_features, analyze_communities, evaluate_model
from insurance_fraud.benchmark import (
    evaluate_carclaims,
    read_carclaims,
    representative_summary,
)
from insurance_fraud.data import generate_claims
from insurance_fraud.neo4j_store import CARCLAIMS_BATCH, load_carclaims
from insurance_fraud.sql_store import write_claims


def test_generator_is_reproducible_and_has_planted_fraud():
    first = generate_claims(records=500, seed=11)
    second = generate_claims(records=500, seed=11)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 500
    assert first["is_fraud"].sum() > 0


def test_invalid_dataset_size_is_rejected():
    with pytest.raises(ValueError, match="at least 100"):
        generate_claims(records=50)


def test_graph_features_and_communities_capture_shared_ring():
    claims = generate_claims(records=500, seed=22)
    enriched = add_graph_features(claims)
    assert (enriched.loc[enriched["is_fraud"] == 1, "contact_customer_count"] > 1).all()
    single_customer_contacts = enriched["contact_customer_count"] == 1
    assert (enriched.loc[single_customer_contacts, "cross_branch_contact"] == 0).all()
    communities = analyze_communities(claims)
    assert communities["high_risk"].any()


def test_model_metrics_are_finite_and_predictions_cover_holdout():
    claims = generate_claims(records=600, seed=31)
    predictions, metrics = evaluate_model(claims, seed=31)
    assert len(predictions) == 150
    assert 0 <= metrics["accuracy"] <= 1
    assert len(metrics["confusion_matrix"]) == 2


def test_sqlite_patterns_and_demo_outputs(tmp_path):
    claims = generate_claims(records=500, seed=19)
    patterns = write_claims(tmp_path / "claims.sqlite", claims)
    assert not patterns.empty
    assert (tmp_path / "claims.sqlite").is_file()


def test_carclaims_import_normalizes_labels_and_keeps_real_identifiers(tmp_path):
    source = pd.DataFrame(
        {
            "PolicyNumber": range(1000, 1120),
            "RepNumber": [index % 4 for index in range(120)],
            "Age": [25 + index % 40 for index in range(120)],
            "VehicleCategory": ["Sedan" if index % 2 else "Sport" for index in range(120)],
            "FraudFound": ["Yes" if index % 5 == 0 else "No" for index in range(120)],
        }
    )
    csv_path = tmp_path / "carclaims.csv"
    source.to_csv(csv_path, index=False)

    claims, labels = read_carclaims(csv_path)
    assert labels.sum() == 24
    assert claims["PolicyNumber"].is_unique
    predictions, metrics = evaluate_carclaims(claims, labels, seed=3)
    assert len(predictions) == 30
    assert metrics["records"] == 120
    assert metrics["excluded_identifier"] == "PolicyNumber"
    summary = representative_summary(claims, labels)
    assert summary["claims"].sum() == 120


def test_carclaims_import_rejects_unknown_labels(tmp_path):
    csv_path = tmp_path / "invalid.csv"
    pd.DataFrame(
        {
            "PolicyNumber": [1, 2],
            "RepNumber": [1, 2],
            "FraudFound": ["Yes", "unknown"],
        }
    ).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="Unsupported FraudFound"):
        read_carclaims(csv_path)


def test_carclaims_neo4j_etl_uses_source_representatives_without_fake_entities(tmp_path):
    csv_path = tmp_path / "carclaims.csv"
    pd.DataFrame(
        {
            "PolicyNumber": [1001, 1002],
            "RepNumber": [3, 4],
            "Age": [31, 45],
            "FraudFound": ["Yes", "No"],
        }
    ).to_csv(csv_path, index=False)
    claims, labels = read_carclaims(csv_path)

    class Result:
        def consume(self):
            return None

    class Session:
        def __init__(self):
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def run(self, query, **parameters):
            self.calls.append((query, parameters))
            return Result()

    class Driver:
        def __init__(self):
            self.session_instance = Session()
            self.database = None

        def session(self, database=None):
            self.database = database
            return self.session_instance

    driver = Driver()
    assert load_carclaims(driver, claims, labels, database="benchmark") == 2
    query, parameters = driver.session_instance.calls[-1]
    assert query == CARCLAIMS_BATCH
    assert driver.database == "benchmark"
    assert parameters["rows"][0]["claim_id"] == "1001"
    assert parameters["rows"][0]["representative_id"] == "3"
    assert parameters["rows"][0]["is_fraud"] == 1
    assert parameters["rows"][0]["features"] == {"Age": 31}
