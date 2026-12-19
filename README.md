# Subscription analytics: revenue, churn and A/B testing

Analysis of a subscription software business: what moves recurring revenue, who is likely to cancel, and whether a new onboarding flow works. Built with SQL (DuckDB), Python and Streamlit.

> All data is synthetic. `src/generate_data.py` simulates 8,000 customers over 24 months, so the findings below describe the simulation, not a real company.

![Dashboard](reports/dashboard.jpg)

## Findings

- **Growth depends on new customers.** Monthly recurring revenue reached $150,643, but existing customers shrink by about 4% a month (average net revenue retention 96.0%).
- **Low usage comes before churn.** Customers with fewer than 5 sessions in a month cancel at 8.7%, against 0.8% for those with 20 or more.
- **$22,432 of monthly revenue is high value and at risk.** It comes from 615 customers with high lifetime spend and low recent usage.
- **The guided onboarding should ship.** Conversion rose from 12.1% to 14.3% (p = 0.0004, 95% interval +1.0 to +3.4 points), with no significant change in support tickets.

![Churn by usage](reports/churn_by_usage.png)

## What is in the repository

| Path | Purpose |
|---|---|
| `sql/mrr_movement.sql` | Revenue bridge: new, returning, upgrades, downgrades, churn |
| `sql/cohort_retention.sql` | Retention by signup quarter |
| `sql/customer_segments.sql` | Segments from engagement, tenure and spend |
| `sql/churn_drivers.sql` | Churn rate by usage, billing term and channel |
| `sql/unit_economics.sql` | First-year revenue against acquisition cost |
| `src/ab_test.py` | Two-proportion test, confidence interval, traffic-split check, guardrail metric |
| `src/churn_model.py` | Logistic regression that ranks customers by churn risk |
| `app.py` | Streamlit dashboard |

## Run it

```bash
pip install -r requirements.txt
python -m src.report      # builds the data, tables and charts
streamlit run app.py      # opens the dashboard
python -m pytest          # runs the tests
```

## Method notes

- The revenue bridge is tested against raw monthly totals, so every dollar of change is explained.
- The churn model trains on earlier months and is tested on the six latest observed months (AUC 0.75). The riskiest 10% of customer-months contain 32% of churn.
- A cohort month is shown only when every customer in the cohort could have reached it.
- Usage and churn are correlated here. In a real business, a test would be needed to show that raising usage reduces churn.
