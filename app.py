"""Interactive dashboard: streamlit run app.py"""
import plotly.graph_objects as go
import streamlit as st

from src.ab_test import evaluate
from src.churn_model import train_and_score
from src.warehouse import connect, run_model

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
BLUES = [[0, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]]

st.set_page_config(page_title="Subscription analytics", layout="wide")


@st.cache_data(show_spinner="Running the models...")
def load():
    con = connect()
    frames = {name: run_model(con, name) for name in (
        "mrr_movement", "cohort_retention", "customer_segments",
        "churn_drivers", "unit_economics")}
    frames["experiment"] = con.table("onboarding_experiment").df()
    frames["churn_metrics"], frames["scores"] = train_and_score(con)
    return frames


def show(fig, hovermode="x unified", **yaxis):
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), hovermode=hovermode,
                      legend=dict(orientation="h", y=1.12), bargap=0.45)
    fig.update_yaxes(gridcolor="#e6e6e6", **yaxis)
    st.plotly_chart(fig, width="stretch")


data = load()
mrr = data["mrr_movement"]
st.title("Subscription analytics")
st.caption("Synthetic data for a fictional software company")

revenue, retention, customers, experiment = st.tabs(
    ["Revenue", "Retention and churn", "Customers", "Onboarding test"])

with revenue:
    now, before = mrr.iloc[-1], mrr.iloc[-2]
    a, b, c, d = st.columns(4)
    a.metric("Closing MRR", f"${now['closing_mrr']:,.0f}",
             f"{now['closing_mrr'] / before['closing_mrr'] - 1:+.1%} vs last month")
    b.metric("Net revenue retention (month)", f"{now['net_revenue_retention']:.1%}")
    c.metric("New MRR", f"${now['new_mrr']:,.0f}")
    d.metric("Churned MRR", f"${-now['churn_mrr']:,.0f}")

    st.subheader("Closing MRR")
    line = go.Scatter(x=mrr["month"], y=mrr["closing_mrr"], name="MRR",
                      line=dict(color=BLUE, width=2))
    show(go.Figure(line), tickprefix="$", rangemode="tozero")

    st.subheader("What moved MRR each month")
    fig = go.Figure()
    for label, values, color in (
            ("New and returning", mrr["new_mrr"] + mrr["reactivation_mrr"], BLUE),
            ("Upgrades", mrr["expansion_mrr"], AQUA),
            ("Downgrades", mrr["contraction_mrr"], ORANGE),
            ("Churn", mrr["churn_mrr"], RED)):
        fig.add_bar(x=mrr["month"], y=values, name=label, marker_color=color,
                    marker_line=dict(color="white", width=1))
    fig.update_layout(barmode="relative")
    show(fig, tickprefix="$")

    st.subheader("Return on acquisition cost, first 12 months")
    st.dataframe(data["unit_economics"], hide_index=True, column_config={
        "channel": "Channel",
        "customers": "Customers",
        "avg_cac": st.column_config.NumberColumn("Average CAC", format="$%.0f"),
        "avg_revenue_12m": st.column_config.NumberColumn("Average revenue", format="$%.0f"),
        "revenue_to_cac": st.column_config.NumberColumn("Revenue / CAC", format="%.1fx"),
    })

with retention:
    st.subheader("Customers still active, by signup quarter")
    table = data["cohort_retention"].pivot(
        index="cohort", columns="months_since_signup", values="retention")
    heat = go.Figure(go.Heatmap(
        z=table, x=table.columns, y=[f"{d.year} Q{d.quarter}" for d in table.index],
        colorscale=BLUES, zmin=0, zmax=1, xgap=2, ygap=2, colorbar_tickformat=".0%",
        hovertemplate="%{y}, month %{x}: %{z:.0%}<extra></extra>"))
    heat.update_xaxes(title="Months since signup")
    show(heat, hovermode="closest", autorange="reversed")

    st.subheader("Monthly churn rate by driver")
    driver = st.selectbox("Driver", data["churn_drivers"]["driver"].unique(), index=2)
    rows = data["churn_drivers"].query("driver == @driver")
    show(go.Figure(go.Bar(
        x=rows["level"], y=rows["monthly_churn_rate"], marker_color=BLUE, width=0.25,
        texttemplate="%{y:.1%}", textposition="outside", name="Churn")), tickformat=".0%")
    model = data["churn_metrics"]
    st.info(f"The churn model scores AUC {model['test_auc']:.2f} on six unseen months. The "
            f"riskiest 10% of customer-months hold "
            f"{model['top_decile_share_of_churn']:.0%} of churn.")

with customers:
    segments = data["customer_segments"].merge(
        data["scores"][["customer_id", "churn_risk"]], on="customer_id")
    left, right = st.columns(2)
    region = left.multiselect("Region", sorted(segments["region"].unique()))
    segment = right.multiselect("Segment", sorted(segments["segment"].unique()))
    view = segments
    if region:
        view = view[view["region"].isin(region)]
    if segment:
        view = view[view["segment"].isin(segment)]
    st.caption(f"{len(view):,} active customers, \\${view['current_mrr'].sum():,.0f} MRR")
    columns = ["customer_id", "segment", "churn_risk", "current_plan", "current_mrr",
               "avg_sessions_3m", "active_months", "channel", "region", "billing_term"]
    st.dataframe(
        view.sort_values("churn_risk", ascending=False)[columns], hide_index=True,
        column_config={
            "customer_id": "Customer", "segment": "Segment", "current_plan": "Plan",
            "churn_risk": st.column_config.NumberColumn("Churn risk", format="percent"),
            "current_mrr": st.column_config.NumberColumn("MRR", format="$%.0f"),
            "avg_sessions_3m": st.column_config.NumberColumn("Sessions (3m avg)", format="%.1f"),
            "active_months": "Active months", "channel": "Channel", "region": "Region",
            "billing_term": "Billing",
        })

with experiment:
    result = evaluate(data["experiment"])
    a, b, c = st.columns(3)
    a.metric("Control conversion", f"{result.control_rate:.1%}")
    b.metric("Guided onboarding", f"{result.treatment_rate:.1%}",
             f"{result.lift * 100:+.1f} points")
    c.metric("p-value", f"{result.p_value:.4f}")
    st.info(result.decision)
    st.write(f"95% confidence interval for the lift: {result.ci_low * 100:.1f} to "
             f"{result.ci_high * 100:.1f} percentage points. Lift this sample could detect "
             f"with 80% power: {result.minimum_detectable_effect * 100:.1f} points.")
