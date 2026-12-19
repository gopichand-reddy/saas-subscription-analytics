"""Next-month churn model, trained on earlier months and tested on later ones."""
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["sessions", "features_used", "tenure", "mrr"]
CATEGORICAL = ["billing_term", "channel"]
FEATURE_SQL = """
SELECT s.customer_id, s.month, s.sessions, s.features_used, s.mrr,
       DATE_DIFF('month', c.signup_month, s.month) AS tenure,
       c.billing_term, c.channel,
       COALESCE(LEAD(s.month) OVER (PARTITION BY s.customer_id ORDER BY s.month)
                > s.month + INTERVAL 1 MONTH, TRUE)::INT AS churned
FROM subscription_months s JOIN customers c USING (customer_id)
"""


def train_and_score(con, test_months=6):
    """Return (metrics, scores) where scores ranks today's active customers by risk."""
    df = con.execute(FEATURE_SQL).df()
    months = sorted(df["month"].unique())
    current = df[df["month"] == months[-1]]  # outcome not known yet
    history = df[df["month"] < months[-1]]
    cutoff = months[-1 - test_months]
    train, test = history[history["month"] < cutoff], history[history["month"] >= cutoff]

    model = make_pipeline(
        make_column_transformer(
            (StandardScaler(), NUMERIC), (OneHotEncoder(drop="first"), CATEGORICAL)),
        LogisticRegression(max_iter=1000),
    ).fit(train[NUMERIC + CATEGORICAL], train["churned"])

    risk = model.predict_proba(test[NUMERIC + CATEGORICAL])[:, 1]
    top = test.assign(risk=risk).nlargest(len(test) // 10, "risk")
    metrics = {
        "train_rows": len(train),
        "test_rows": len(test),
        "test_auc": roc_auc_score(test["churned"], risk),
        "base_churn_rate": test["churned"].mean(),
        "top_decile_churn_rate": top["churned"].mean(),
        "top_decile_share_of_churn": top["churned"].sum() / test["churned"].sum(),
    }
    scores = current[["customer_id", "mrr"]].assign(
        churn_risk=model.predict_proba(current[NUMERIC + CATEGORICAL])[:, 1])
    return metrics, scores.sort_values("churn_risk", ascending=False, ignore_index=True)
