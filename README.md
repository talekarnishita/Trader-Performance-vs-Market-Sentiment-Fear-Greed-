# Trader Performance vs Market Sentiment (Fear/Greed)

Analyzing how Bitcoin market sentiment relates to trader behavior and performance on Hyperliquid.

## Setup & How to Run

```bash
pip install -r requirements.txt
```

**Jupyter Notebook** (main analysis):
```bash
jupyter notebook analysis.ipynb
```

**Streamlit Dashboard** (interactive exploration):
```bash
streamlit run streamlit_app.py
```

## Project Structure

```
assignment/
  data/
    sentiment_data.csv          # Bitcoin Fear/Greed Index (2018–2025)
    trader_data.csv             # Hyperliquid trader executions (2023–2025)
  analysis.ipynb                # Full analysis: Parts A, B, C + Bonus
  streamlit_app.py              # Interactive dashboard
  output_charts/                # All generated charts (PNG)
  requirements.txt
  README.md
```

## Datasets

| Dataset | Rows | Columns | Date Range | Key Fields |
|---------|------|---------|------------|------------|
| Sentiment | 2,644 | 4 | 2018-02-01 to 2025-05-02 | date, value (0–100), classification |
| Trader | 211,224 | 16 | 2023-05-01 to 2025-05-01 | Account, Size USD, Direction, Closed PnL |

After merging on date, the analysis covers **479 overlapping days**, **32 unique accounts**, and **211,218 trades**.

---

## Methodology

1. **Data Preparation**: Parsed timestamps, aligned datasets by date, and computed daily per-trader metrics — PnL, win rate, trade count, average position size, long/short ratio, and market-order percentage. Sentiment was mapped to three regimes: Fear (index < 40), Neutral (40–60), Greed (> 60).

2. **Performance Analysis**: Compared PnL distributions, win rates, and drawdown proxies across sentiment regimes using box/violin plots and Mann-Whitney U tests.

3. **Behavioral Analysis**: Measured how trade frequency, position sizing, long/short bias, and order aggressiveness shift between Fear and Greed days. Built a correlation heatmap between the sentiment index and behavioral metrics.

4. **Segmentation**: Split the 32 traders into three segment pairs — high/low leverage (by median trade size), frequent/infrequent (by median daily trade count), and consistent winners/inconsistent (by Sharpe-proxy quartile) — then analyzed each segment's response to sentiment.

5. **Predictive Model**: Trained a Random Forest and Logistic Regression to predict next-day profitability bucket (Profitable / Flat / Unprofitable) using sentiment + lagged behavioral features. Evaluated via precision, recall, and confusion matrix.

6. **Clustering**: Applied K-Means (k=4) on standardized trader-level features and visualized with PCA to identify behavioral archetypes.

---

## Key Insights

### Insight 1: Greed days produce more consistently positive outcomes
Greed-day trades have a **64.3% positive-PnL rate** (median daily PnL $265) compared to Fear's **60.4%** (median $123). While mean PnL is higher on Fear days due to outlier gains from skilled traders, the median tells a different story — the typical trader is better off during Greed.

### Insight 2: Traders are more active during Fear, not Greed
Contrary to expectation, average trades per day is **105.4 during Fear** vs **76.9 during Greed**. Fear-driven volatility attracts more trading activity, particularly from high-frequency accounts chasing short-term dislocations.

### Insight 3: Consistent winners are sentiment-resilient
Top-quartile Sharpe traders maintain win rates of **~72–74%** regardless of regime, while inconsistent traders hover at **~59%** in all conditions. The best traders do not change strategy based on sentiment — they profit from discipline, not directional bets.

### Insight 4: Cluster analysis reveals four archetypes
- **Steady Performers** (9 traders): High win rate (73%), moderate size, consistent PnL
- **Short-Biased Speculators** (14 traders): Lower win rate (42%), balanced L/S, moderate PnL
- **Large-Cap Winners** (8 traders): Large positions ($18K avg), high L/S ratio (2.4), strong PnL
- **Outlier Whale** (1 trader): $66K avg daily PnL, extreme scale

---

## Strategy Recommendations

| # | Rule | Trigger | Target Segment | Rationale |
|---|------|---------|----------------|-----------|
| 1 | **Reduce position sizes 30–50%** and switch to limit orders | Fear/Greed Index < 40 | Inconsistent / high-leverage traders | Inconsistent traders show wider PnL dispersion during Fear; limiting exposure protects against outsized drawdowns without sacrificing the upside captured by skilled traders. |
| 2 | **Increase long bias** and maintain high trade frequency | Fear/Greed Index > 60 | Frequent traders | Greed days align with positive momentum; frequent traders who tilt long see the highest median PnL. The 64.3% positive-day rate during Greed supports a bullish tilt. |

---

## Bonus: Predictive Model Performance

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Random Forest | 66% | 0.36 |
| Logistic Regression | 68% | 0.34 |

Top features by importance: current-day PnL, lagged PnL, sentiment value, trade count. The models perform best at predicting profitable days (F1 = 0.79–0.80) but struggle with the minority Flat and Unprofitable classes due to class imbalance. Sentiment alone is a weak predictor — behavioral momentum (lagged PnL, trade count) carries more signal.
