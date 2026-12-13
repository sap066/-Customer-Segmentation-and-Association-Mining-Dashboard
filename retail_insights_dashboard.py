import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Customer Intelligence Dashboard", page_icon="🛍️", layout="wide")

st.title("🛍️ Customer Segmentation & Association Mining")
st.caption("K-Means customer profiling • Apriori market-basket analysis")

DEFAULT_FILE = "datasets/retail_purchase_records.csv"

@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
    else:
        data = pd.read_csv(DEFAULT_FILE)
    required = {"customer_id", "order_id", "order_date", "product", "quantity", "unit_price"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    data["order_date"] = pd.to_datetime(data["order_date"], errors="coerce")
    data["quantity"] = pd.to_numeric(data["quantity"], errors="coerce")
    data["unit_price"] = pd.to_numeric(data["unit_price"], errors="coerce")
    data = data.dropna(subset=["customer_id", "order_id", "order_date", "product", "quantity", "unit_price"])
    data = data[(data["quantity"] > 0) & (data["unit_price"] >= 0)].copy()
    data["sales"] = data["quantity"] * data["unit_price"]
    if "category" not in data.columns:
        data["category"] = "Uncategorized"
    return data

def build_customer_features(data):
    snapshot = data["order_date"].max() + pd.Timedelta(days=1)
    features = data.groupby("customer_id").agg(
        recency_days=("order_date", lambda x: (snapshot - x.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("sales", "sum"),
        total_items=("quantity", "sum"),
        avg_order_value=("sales", lambda x: x.sum() / max(data.loc[x.index, "order_id"].nunique(), 1)),
    )
    category_spend = data.pivot_table(index="customer_id", columns="category", values="sales", aggfunc="sum", fill_value=0)
    category_spend.columns = [f"spend_{str(c).lower().replace(' ', '_')}" for c in category_spend.columns]
    features = features.join(category_spend, how="left").fillna(0)
    return features

def run_clustering(features, k):
    # Log transform skewed positive spend/frequency variables, then standardize.
    model_features = features.copy()
    for col in model_features.columns:
        if (model_features[col] >= 0).all():
            model_features[col] = np.log1p(model_features[col])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(model_features)
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)
    result = features.copy()
    result["segment"] = labels.astype(str)
    score = silhouette_score(scaled, labels) if len(set(labels)) > 1 and len(features) > k else np.nan
    return result, score

def build_baskets(data):
    basket = data.groupby(["order_id", "product"])["quantity"].sum().unstack(fill_value=0)
    return basket.gt(0)

def run_apriori(data, min_support, min_confidence):
    basket = build_baskets(data)
    frequent = apriori(basket, min_support=min_support, use_colnames=True)
    if frequent.empty:
        return pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
    if rules.empty:
        return rules
    rules = rules.sort_values(["lift", "confidence", "support"], ascending=False)
    rules["antecedents_text"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["consequents_text"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
    return rules

def segment_label(profile, overall):
    spend = profile["monetary"]
    freq = profile["frequency"]
    recency = profile["recency_days"]
    if spend >= overall["monetary"] * 1.25 and freq >= overall["frequency"]:
        return "High-value loyal customers"
    if freq >= overall["frequency"] * 1.2 and spend < overall["monetary"]:
        return "Frequent value shoppers"
    if recency > overall["recency_days"] * 1.2:
        return "At-risk / inactive customers"
    if spend >= overall["monetary"]:
        return "Premium / high-spend customers"
    return "Developing customers"

def recommendations_for_segment(label, rules_text):
    if "High-value" in label or "Premium" in label:
        return "Reward retention with VIP tiers, early access and bundles built around high-lift product pairs."
    if "Frequent" in label:
        return "Use replenishment reminders, multi-buy offers and low-friction cross-sells from the strongest association rules."
    if "At-risk" in label:
        return "Launch win-back campaigns with a relevant paired-product offer; suppress discounts for customers who recently purchased."
    return "Use onboarding journeys, starter bundles and personalized recommendations to grow basket size and repeat purchase."

try:
    uploaded = st.sidebar.file_uploader("Upload transaction CSV (optional)", type=["csv"])
    data = load_data(uploaded)
except Exception as exc:
    st.error(f"Could not load data: {exc}")
    st.info("Use the included data/transactions.csv or upload a CSV with the required columns.")
    st.stop()

st.sidebar.header("Analysis settings")
k = st.sidebar.slider("Number of customer segments (K)", 3, 8, 3)
min_support = st.sidebar.slider("Apriori minimum support", 0.01, 0.20, 0.01, 0.01)
min_confidence = st.sidebar.slider("Minimum confidence", 0.50, 1.00, 0.50, 0.05)
top_n = st.sidebar.slider("Association rules to display", 5, 25, 10)

features = build_customer_features(data)
clustered, silhouette = run_clustering(features, k)
overall = features.mean(numeric_only=True)
profiles = clustered.groupby("segment").mean(numeric_only=True)
profiles["customer_count"] = clustered.groupby("segment").size()
profiles["share_pct"] = profiles["customer_count"] / len(clustered) * 100
profiles["segment_name"] = [segment_label(profiles.loc[s], overall) for s in profiles.index]
name_map = profiles["segment_name"].to_dict()
clustered["segment_name"] = clustered["segment"].map(name_map)
rules = run_apriori(data, min_support, min_confidence)

# KPI row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{data.customer_id.nunique():,}")
c2.metric("Transactions", f"{data.order_id.nunique():,}")
c3.metric("Products", f"{data['product'].nunique():,}")
c4.metric("Association rules", f"{len(rules):,}")
st.divider()

tab1, tab2, tab3, tab4 = st.tabs(["Customer segments", "Segment profiles", "Association rules", "Business insights"])

with tab1:
    st.subheader("Customer cluster map")
    st.write("Each point represents one customer. The chart uses PCA to project the standardized customer features into two dimensions.")
    model_features = features.copy()
    for col in model_features.columns:
        if (model_features[col] >= 0).all():
            model_features[col] = np.log1p(model_features[col])
    scaled = StandardScaler().fit_transform(model_features)
    coords = PCA(n_components=2, random_state=42).fit_transform(scaled)
    scatter = clustered[["segment", "segment_name"]].copy()
    scatter["PCA 1"], scatter["PCA 2"] = coords[:, 0], coords[:, 1]
    scatter["customer_id"] = scatter.index
    fig = px.scatter(scatter, x="PCA 1", y="PCA 2", color="segment_name",
                     hover_data=["customer_id", "segment"], title="K-Means customer segments",
                     labels={"segment_name": "Customer segment"})
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"K = {k} • Silhouette score = {silhouette:.3f}" if pd.notna(silhouette) else f"K = {k}")
    st.dataframe(profiles[["segment_name", "customer_count", "share_pct"]].rename(
        columns={"segment_name":"Segment", "customer_count":"Customers", "share_pct":"Customer share (%)"}
    ).style.format({"Customer share (%)":"{:.1f}%"}), use_container_width=True)

with tab2:
    st.subheader("Segment profiles")
    metric = st.selectbox("Choose profile metric", ["monetary", "frequency", "recency_days", "avg_order_value", "total_items"])
    chart_df = profiles.reset_index()
    fig = px.bar(chart_df, x="segment_name", y=metric, color="segment_name",
                 title=f"Average {metric.replace('_', ' ').title()} by segment",
                 labels={"segment_name":"Segment", metric: f"Average {metric.replace('_', ' ')}"})
    st.plotly_chart(fig, use_container_width=True)
    profile_cols = ["segment_name", "customer_count", "share_pct", "recency_days", "frequency", "monetary", "avg_order_value", "total_items"]
    st.dataframe(profiles[profile_cols].rename(columns={
        "segment_name":"Segment", "customer_count":"Customers", "share_pct":"Share (%)",
        "recency_days":"Avg recency (days)", "frequency":"Avg orders", "monetary":"Avg spend",
        "avg_order_value":"Avg order value", "total_items":"Avg items"
    }).style.format({"Share (%)":"{:.1f}%", "Avg recency (days)":"{:.1f}", "Avg orders":"{:.1f}",
                     "Avg spend":"{:.2f}", "Avg order value":"{:.2f}", "Avg items":"{:.1f}"}),
       use_container_width=True)

with tab3:
    st.subheader("Top product association rules")
    st.caption("Support = share of baskets containing both sides; confidence = likelihood of the consequent given the antecedent; lift > 1 indicates a positive association.")
    if rules.empty:
        st.warning("No rules found for these thresholds. Try lowering support or confidence.")
    else:
        display = rules.head(top_n)[["antecedents_text", "consequents_text", "support", "confidence", "lift"]].copy()
        display.columns = ["If basket contains", "Then likely contains", "Support", "Confidence", "Lift"]
        st.dataframe(display.style.format({"Support":"{:.3f}", "Confidence":"{:.3f}", "Lift":"{:.2f}"}), use_container_width=True)
        rule_plot = display.head(10).copy()
        rule_plot["Rule"] = rule_plot["If basket contains"] + " → " + rule_plot["Then likely contains"]
        fig = px.bar(rule_plot.sort_values("Lift"), x="Lift", y="Rule", orientation="h",
                     title="Top association rules by lift", hover_data=["Support", "Confidence"])
        st.plotly_chart(fig, use_container_width=True)
        csv = rules.drop(columns=["antecedents", "consequents"], errors="ignore").to_csv(index=False).encode("utf-8")
        st.download_button("Download association rules CSV", csv, "association_rules.csv", "text/csv")

with tab4:
    st.subheader("Actionable business recommendations")
    if rules.empty:
        rule_summary = "No association rules met the selected thresholds."
    else:
        top_rules = rules.head(5)
        rule_summary = "; ".join(
            f"{r.antecedents_text} → {r.consequents_text} (lift {r.lift:.2f})"
            for r in top_rules.itertuples()
        )
    for seg in profiles.index:
        label = profiles.loc[seg, "segment_name"]
        count = int(profiles.loc[seg, "customer_count"])
        st.markdown(f"**{label}** — {count} customers ({profiles.loc[seg, 'share_pct']:.1f}%)")
        st.write(recommendations_for_segment(label, rule_summary))
        st.caption(f"Profile: average spend {profiles.loc[seg, 'monetary']:.2f}; "
                   f"orders {profiles.loc[seg, 'frequency']:.1f}; "
                   f"recency {profiles.loc[seg, 'recency_days']:.1f} days.")
        st.divider()
    st.markdown("**Association-based merchandising idea**")
    if not rules.empty:
        best = rules.iloc[0]
        st.write(f"Test a bundle or adjacent shelf placement for **{best.antecedents_text}** with **{best.consequents_text}**. "
                 f"This rule has support {best.support:.3f}, confidence {best.confidence:.3f}, and lift {best.lift:.2f}.")
    st.markdown("**Method notes**")
    st.write("Customer features include recency, purchase frequency, monetary value, total items, average order value and category-level spend. "
             "Features are log-transformed where non-negative and standardized before K-Means. Association mining treats each order as a basket "
             "and each product as present/absent. Segment names are heuristic labels based on each cluster's average RFM profile; validate them "
             "with business context before launching campaigns.")

with st.expander("Data preview and quality checks"):
    st.write(f"Rows after cleaning: {len(data):,}")
    st.dataframe(data.head(20), use_container_width=True)
