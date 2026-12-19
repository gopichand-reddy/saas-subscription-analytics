from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.ab_test import evaluate, two_proportion_test
from src.churn_model import train_and_score
from src.generate_data import generate
from src.warehouse import connect, run_model


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    return connect(generate(tmp_path_factory.mktemp("data"), n_customers=1500, seed=7))


def test_mrr_bridge_matches_the_raw_monthly_totals(con):
    bridge = run_model(con, "mrr_movement")
    actual = con.execute(
        "SELECT SUM(mrr) AS mrr FROM subscription_months GROUP BY month ORDER BY month").df()
    np.testing.assert_allclose(bridge["closing_mrr"], actual["mrr"])


def test_mrr_movements_on_a_hand_worked_example():
    """Customer 1 joins, upgrades, leaves for a month and returns. Customer 2 stays flat."""
    small = duckdb.connect()
    small.execute("""CREATE TABLE subscription_months AS SELECT * FROM (VALUES
        (1, DATE '2024-01-01', 10.0), (1, DATE '2024-02-01', 25.0), (1, DATE '2024-04-01', 25.0),
        (2, DATE '2024-01-01', 10.0), (2, DATE '2024-02-01', 10.0),
        (2, DATE '2024-03-01', 10.0), (2, DATE '2024-04-01', 10.0)) t(customer_id, month, mrr)""")
    out = run_model(small, "mrr_movement")
    assert out["new_mrr"].tolist() == [20, 0, 0, 0]
    assert out["expansion_mrr"].tolist() == [0, 15, 0, 0]
    assert out["churn_mrr"].tolist() == [0, 0, -25, 0]
    assert out["reactivation_mrr"].tolist() == [0, 0, 0, 25]
    assert out["closing_mrr"].tolist() == [20, 35, 10, 35]


def test_cohort_retention_starts_at_100_percent(con):
    cohorts = run_model(con, "cohort_retention")
    assert (cohorts.loc[cohorts["months_since_signup"] == 0, "retention"] == 1).all()
    assert cohorts["retention"].between(0, 1).all()


def test_every_active_customer_gets_exactly_one_segment(con):
    segments = run_model(con, "customer_segments")
    active = con.execute("""SELECT COUNT(*) FROM subscription_months
        WHERE month = (SELECT MAX(month) FROM subscription_months)""").fetchone()[0]
    assert len(segments) == segments["customer_id"].nunique() == active


def test_z_test_agrees_with_scipy_chi_square():
    *_, p = two_proportion_test(120, 1000, 150, 1000)
    expected = stats.chi2_contingency([[120, 880], [150, 850]], correction=False).pvalue
    assert p == pytest.approx(expected)


def test_false_positive_rate_is_close_to_five_percent():
    rng = np.random.default_rng(0)
    draws = rng.binomial(2000, 0.12, size=(3000, 2))
    rate = np.mean([two_proportion_test(a, 2000, b, 2000)[3] < 0.05 for a, b in draws])
    assert 0.035 < rate < 0.065


def test_uneven_traffic_split_invalidates_the_experiment():
    df = pd.DataFrame({"variant": ["control"] * 6000 + ["guided"] * 5000,
                       "converted": [0, 1] * 5500, "support_tickets": [0, 1] * 5500})
    assert evaluate(df).decision.startswith("Invalid")


def test_churn_model_beats_chance_on_future_months(con):
    metrics, scores = train_and_score(con)
    assert metrics["test_auc"] > 0.6
    assert scores["churn_risk"].between(0, 1).all()


def test_dashboard_renders_without_errors():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).parents[1] / "app.py", default_timeout=90).run()
    assert not app.exception
    assert len(app.tabs) == 4
