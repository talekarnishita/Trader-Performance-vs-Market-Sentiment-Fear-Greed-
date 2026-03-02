"""
Trader Performance vs Market Sentiment — Interactive Dashboard
Run: streamlit run streamlit_app.py
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(page_title="Trader × Sentiment Dashboard", page_icon="📊", layout="wide")

PALETTE = {"Fear": "#e74c3c", "Neutral": "#95a5a6", "Greed": "#27ae60"}
FINE_PALETTE = {
    "Extreme Fear": "#c0392b", "Fear": "#e74c3c", "Neutral": "#95a5a6",
    "Greed": "#27ae60", "Extreme Greed": "#1e8449",
}


@st.cache_data
def load_data():
    sentiment_df = pd.read_csv("data/sentiment_data.csv")
    trader_df = pd.read_csv("data/trader_data.csv")

    sentiment_df["date"] = pd.to_datetime(sentiment_df["date"])
    trader_df["Timestamp IST"] = pd.to_datetime(trader_df["Timestamp IST"], format="%d-%m-%Y %H:%M")
    trader_df["trade_date"] = trader_df["Timestamp IST"].dt.normalize()

    for col in ["Execution Price", "Size Tokens", "Size USD", "Closed PnL", "Fee", "Start Position"]:
        trader_df[col] = pd.to_numeric(trader_df[col], errors="coerce")

    merged = trader_df.merge(
        sentiment_df[["date", "value", "classification"]],
        left_on="trade_date", right_on="date", how="inner",
    ).drop(columns=["date"])
    merged["value"] = merged["value"].astype(int)
    merged["sentiment_regime"] = merged["classification"].map({
        "Extreme Fear": "Fear", "Fear": "Fear", "Neutral": "Neutral",
        "Greed": "Greed", "Extreme Greed": "Greed",
    })

    long_dirs = {"Open Long", "Close Short", "Buy", "Short > Long"}
    short_dirs = {"Open Short", "Close Long", "Sell", "Long > Short"}
    merged["side_class"] = merged["Direction"].apply(
        lambda d: "long" if d in long_dirs else ("short" if d in short_dirs else "other")
    )
    merged["is_market_order"] = (merged["Crossed"] == "TRUE").astype(int)

    pnl_trades = merged[merged["Closed PnL"] != 0].copy()
    pnl_trades["is_win"] = (pnl_trades["Closed PnL"] > 0).astype(int)

    daily_account = merged.groupby(
        ["trade_date", "Account", "sentiment_regime", "classification", "value"]
    ).agg(
        daily_pnl=("Closed PnL", "sum"),
        total_trades=("Trade ID", "count"),
        avg_trade_size=("Size USD", "mean"),
        total_volume=("Size USD", "sum"),
        market_order_pct=("is_market_order", "mean"),
        long_count=("side_class", lambda x: (x == "long").sum()),
        short_count=("side_class", lambda x: (x == "short").sum()),
    ).reset_index()

    win_rates = pnl_trades.groupby(["trade_date", "Account"]).agg(
        wins=("is_win", "sum"), pnl_trades_count=("is_win", "count"),
    ).reset_index()
    win_rates["win_rate"] = win_rates["wins"] / win_rates["pnl_trades_count"]

    daily_account = daily_account.merge(win_rates, on=["trade_date", "Account"], how="left")
    daily_account["win_rate"] = daily_account["win_rate"].fillna(0)
    daily_account["long_short_ratio"] = daily_account["long_count"] / daily_account["short_count"].replace(0, np.nan)
    daily_account["long_short_ratio"] = daily_account["long_short_ratio"].fillna(1.0)

    account_profiles = daily_account.groupby("Account").agg(
        total_pnl=("daily_pnl", "sum"),
        mean_daily_pnl=("daily_pnl", "mean"),
        std_daily_pnl=("daily_pnl", "std"),
        mean_win_rate=("win_rate", "mean"),
        mean_trade_size=("avg_trade_size", "mean"),
        mean_daily_trades=("total_trades", "mean"),
        total_trading_days=("trade_date", "nunique"),
        mean_ls_ratio=("long_short_ratio", "mean"),
        mean_market_order_pct=("market_order_pct", "mean"),
        total_volume=("total_volume", "sum"),
    ).reset_index()
    account_profiles["sharpe_proxy"] = (
        account_profiles["mean_daily_pnl"] / account_profiles["std_daily_pnl"].replace(0, np.nan)
    ).fillna(0)

    cluster_feats = [
        "mean_daily_pnl", "std_daily_pnl", "mean_win_rate", "mean_trade_size",
        "mean_daily_trades", "total_trading_days", "mean_ls_ratio", "mean_market_order_pct",
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(account_profiles[cluster_feats].values)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    account_profiles["cluster"] = km.fit_predict(X_scaled)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    account_profiles["pca1"] = X_pca[:, 0]
    account_profiles["pca2"] = X_pca[:, 1]

    return sentiment_df, daily_account, account_profiles, pca


sentiment_df, daily_account, account_profiles, pca_model = load_data()

# ── Sidebar ──────────────────────────────────────────────────
st.sidebar.title("Filters")

date_min = daily_account["trade_date"].min().date()
date_max = daily_account["trade_date"].max().date()
date_range = st.sidebar.date_input("Date range", value=(date_min, date_max), min_value=date_min, max_value=date_max)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    start_date, end_date = pd.Timestamp(date_min), pd.Timestamp(date_max)

all_accounts = sorted(daily_account["Account"].unique())
short_labels = {a: a[:10] + "..." for a in all_accounts}
selected_accounts = st.sidebar.multiselect(
    "Accounts", options=all_accounts, default=all_accounts,
    format_func=lambda a: short_labels[a],
)

regime_filter = st.sidebar.multiselect("Sentiment regime", options=["Fear", "Neutral", "Greed"], default=["Fear", "Neutral", "Greed"])

mask = (
    (daily_account["trade_date"] >= start_date) &
    (daily_account["trade_date"] <= end_date) &
    (daily_account["Account"].isin(selected_accounts)) &
    (daily_account["sentiment_regime"].isin(regime_filter))
)
filtered = daily_account[mask].copy()

# ── Header ───────────────────────────────────────────────────
st.title("Trader Performance vs Market Sentiment")
st.markdown("Interactive exploration of how Fear/Greed sentiment relates to Hyperliquid trader behavior.")

# ── KPIs ─────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Trades", f"{filtered['total_trades'].sum():,.0f}")
col2.metric("Trading Days", f"{filtered['trade_date'].nunique()}")
col3.metric("Aggregate PnL", f"${filtered['daily_pnl'].sum():,.0f}")
col4.metric("Avg Win Rate", f"{filtered['win_rate'].mean():.1%}")
col5.metric("Active Accounts", f"{filtered['Account'].nunique()}")

# ── Tab layout ───────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["Sentiment Timeline", "Performance Analysis", "Trader Segments", "Cluster Explorer"])

# ── Tab 1: Sentiment Timeline ────────────────────────────────
with tab1:
    st.subheader("Sentiment Index & Daily PnL Over Time")

    daily_agg = filtered.groupby(["trade_date", "sentiment_regime", "value"]).agg(
        total_pnl=("daily_pnl", "sum"),
        total_trades=("total_trades", "sum"),
    ).reset_index()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for regime in ["Fear", "Neutral", "Greed"]:
        sub = daily_agg[daily_agg["sentiment_regime"] == regime].sort_values("trade_date")
        fig.add_trace(go.Bar(
            x=sub["trade_date"], y=sub["total_pnl"], name=f"PnL ({regime})",
            marker_color=PALETTE[regime], opacity=0.6,
        ), secondary_y=False)

    sent_filtered = sentiment_df[
        (sentiment_df["date"] >= start_date) & (sentiment_df["date"] <= end_date)
    ].sort_values("date")
    fig.add_trace(go.Scatter(
        x=sent_filtered["date"], y=sent_filtered["value"],
        name="Fear/Greed Index", line=dict(color="black", width=1.5), mode="lines",
    ), secondary_y=True)
    fig.update_layout(barmode="stack", height=450, legend=dict(orientation="h", y=1.12))
    fig.update_yaxes(title_text="Daily PnL (USD)", secondary_y=False)
    fig.update_yaxes(title_text="Fear/Greed Index", secondary_y=True)
    st.plotly_chart(fig, width="stretch")

# ── Tab 2: Performance Analysis ──────────────────────────────
with tab2:
    st.subheader("Performance by Sentiment Regime")

    c1, c2 = st.columns(2)
    with c1:
        fig_pnl = px.box(
            filtered, x="sentiment_regime", y="daily_pnl",
            color="sentiment_regime", color_discrete_map=PALETTE,
            category_orders={"sentiment_regime": ["Fear", "Neutral", "Greed"]},
            title="Daily PnL Distribution",
        )
        fig_pnl.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig_pnl, width="stretch")

    with c2:
        fig_wr = px.box(
            filtered, x="sentiment_regime", y="win_rate",
            color="sentiment_regime", color_discrete_map=PALETTE,
            category_orders={"sentiment_regime": ["Fear", "Neutral", "Greed"]},
            title="Win Rate Distribution",
        )
        fig_wr.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig_wr, width="stretch")

    st.subheader("Behavioral Metrics")
    metric_choice = st.selectbox("Metric", ["total_trades", "avg_trade_size", "long_short_ratio", "market_order_pct"])
    behavior_agg = filtered.groupby("sentiment_regime")[metric_choice].mean().reindex(["Fear", "Neutral", "Greed"])
    fig_beh = px.bar(
        x=behavior_agg.index, y=behavior_agg.values,
        color=behavior_agg.index, color_discrete_map=PALETTE,
        labels={"x": "Regime", "y": metric_choice.replace("_", " ").title()},
        title=f"Mean {metric_choice.replace('_', ' ').title()} by Regime",
    )
    fig_beh.update_layout(showlegend=False, height=350)
    st.plotly_chart(fig_beh, width="stretch")

# ── Tab 3: Segments ──────────────────────────────────────────
with tab3:
    st.subheader("Trader Segment Comparison")

    median_ts = account_profiles["mean_trade_size"].median()
    median_dt = account_profiles["mean_daily_trades"].median()
    sharpe_75 = account_profiles["sharpe_proxy"].quantile(0.75)

    seg_map = account_profiles.set_index("Account")[[]].copy()
    seg_map["leverage_segment"] = np.where(account_profiles.set_index("Account")["mean_trade_size"] >= median_ts, "High Leverage", "Low Leverage")
    seg_map["frequency_segment"] = np.where(account_profiles.set_index("Account")["mean_daily_trades"] >= median_dt, "Frequent", "Infrequent")
    seg_map["consistency_segment"] = np.where(account_profiles.set_index("Account")["sharpe_proxy"] >= sharpe_75, "Consistent Winner", "Inconsistent")

    daily_seg = filtered.merge(seg_map, left_on="Account", right_index=True, how="left")

    seg_choice = st.radio("Segment type", ["leverage_segment", "frequency_segment", "consistency_segment"], horizontal=True)
    seg_metric = st.selectbox("Metric to compare", ["daily_pnl", "win_rate", "total_trades", "avg_trade_size"])

    pivot = daily_seg.groupby([seg_choice, "sentiment_regime"])[seg_metric].mean().reset_index()
    fig_seg = px.bar(
        pivot, x=seg_choice, y=seg_metric, color="sentiment_regime",
        color_discrete_map=PALETTE, barmode="group",
        category_orders={"sentiment_regime": ["Fear", "Neutral", "Greed"]},
        title=f"Mean {seg_metric.replace('_', ' ').title()} by {seg_choice.replace('_', ' ').title()} × Sentiment",
    )
    fig_seg.update_layout(height=400)
    st.plotly_chart(fig_seg, width="stretch")

    st.subheader("Trader Performance Table")
    display_cols = ["Account", "total_pnl", "mean_daily_pnl", "mean_win_rate", "mean_trade_size",
                    "mean_daily_trades", "total_trading_days", "sharpe_proxy"]
    display_df = account_profiles[account_profiles["Account"].isin(selected_accounts)][display_cols].copy()
    display_df["Account"] = display_df["Account"].str[:12] + "..."
    display_df = display_df.sort_values("total_pnl", ascending=False).reset_index(drop=True)
    st.dataframe(display_df.style.format({
        "total_pnl": "${:,.0f}", "mean_daily_pnl": "${:,.2f}",
        "mean_win_rate": "{:.1%}", "mean_trade_size": "${:,.0f}",
        "mean_daily_trades": "{:.1f}", "sharpe_proxy": "{:.4f}",
    }), width="stretch")

# ── Tab 4: Cluster Explorer ──────────────────────────────────
with tab4:
    st.subheader("Trader Behavioral Archetypes (K-Means Clustering)")

    fig_cluster = px.scatter(
        account_profiles, x="pca1", y="pca2", color="cluster",
        hover_data=["Account", "total_pnl", "mean_win_rate", "mean_trade_size"],
        labels={
            "pca1": f"PC1 ({pca_model.explained_variance_ratio_[0]:.1%})",
            "pca2": f"PC2 ({pca_model.explained_variance_ratio_[1]:.1%})",
            "cluster": "Cluster",
        },
        title="PCA Projection of Trader Clusters",
        color_continuous_scale="Viridis",
    )
    fig_cluster.update_traces(marker=dict(size=14, line=dict(width=1, color="black")))
    fig_cluster.update_layout(height=500)
    st.plotly_chart(fig_cluster, width="stretch")

    st.subheader("Cluster Profiles")
    cluster_feats = [
        "mean_daily_pnl", "std_daily_pnl", "mean_win_rate", "mean_trade_size",
        "mean_daily_trades", "total_trading_days", "mean_ls_ratio", "mean_market_order_pct",
    ]
    cluster_summary = account_profiles.groupby("cluster")[cluster_feats].mean().round(2)
    st.dataframe(cluster_summary, width="stretch")
