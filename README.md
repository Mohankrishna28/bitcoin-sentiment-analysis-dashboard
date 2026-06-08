# Bitcoin Sentiment vs Trader Performance Analysis

**Quantitative Research Internship Submission for Primetrade.ai**
**Prepared by Mohan Krishna**

---

## 📋 Overview

This project investigates the relationship between **Bitcoin market sentiment** (Fear & Greed Index) and **Hyperliquid trader performance**. It combines 2,644 days of sentiment data with 211,224 trade records to uncover statistically significant patterns in trader profitability, risk-taking behavior, and coin-level resilience across different sentiment regimes.

### Key Findings

- **Sentiment significantly impacts profitability** — Kruskal-Wallis test confirms statistically significant PnL differences across sentiment regimes
- **Greed regimes produce higher returns** — Both average PnL and win rates are higher during Greed/Extreme Greed
- **Traders increase aggression during Greed** — Larger position sizes and higher estimated exposure
- **Extreme performance concentration** — Top 10% of traders capture the vast majority of profits
- **Sentiment transitions are tradeable signals** — Fear→Greed transitions show positive 3-day returns

---

## 📁 Repository Structure

```
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
├── generate_all.py                        # Master script — generates all deliverables
├── fear_greed_index.csv                   # Bitcoin Fear & Greed Index (2018–2025)
├── historical_data.csv                    # Hyperliquid trade data (211K+ trades)
├── dashboard.html                         # Interactive Plotly dashboard (6 tabs)
├── dashboard_data.json                    # Analytics JSON consumed by dashboard
├── Executive_Report.html                  # Print-ready executive report
├── Primetrade_Sentiment_Analysis.ipynb    # Jupyter notebook with full analysis
└── charts/                                # 15 publication-quality PNG charts
    ├── avg_pnl_by_sentiment.png
    ├── win_rate_by_sentiment.png
    ├── daily_pnl_timeline.png
    ├── correlation_heatmap.png
    └── ... (15 charts total)
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Master Script

```bash
python generate_all.py
```

This single command generates all deliverables:
- ✅ 15 publication-quality charts → `charts/`
- ✅ Jupyter notebook → `Primetrade_Sentiment_Analysis.ipynb`
- ✅ Executive report → `Executive_Report.html`
- ✅ Dashboard data → `dashboard_data.json`
- ✅ Injects live data into `dashboard.html`

### 3. View the Dashboard

Open `dashboard.html` in any modern browser, or serve it locally:

```bash
python -m http.server 8080
# Then open http://localhost:8080/dashboard.html
```

---

## 📊 Deliverables

### 1. Interactive Dashboard (`dashboard.html`)

A premium dark-themed Plotly dashboard with 6 tabs:

| Tab | Content |
|-----|---------|
| **Sentiment** | Avg PnL, Win Rate (95% CI), Total PnL, Median vs Avg |
| **Risk** | Trade Size by Sentiment, PnL by Position Ratio, Loss Rate |
| **Activity** | Daily PnL Timeline with 7-day MA, Volume, Trade Frequency |
| **Traders** | Cohort Analysis (Top 10%/Middle 80%/Bottom 10%), Leaderboard |
| **Coins** | Top/Worst Coins, Resilience Scores |
| **Advanced** | Kruskal-Wallis Test, Profit Factor, Sharpe Ratio, Correlation Heatmap |

Plus animated KPI cards, Key Insights, and Actionable Recommendations.

### 2. Jupyter Notebook (`Primetrade_Sentiment_Analysis.ipynb`)

Fully commented, reproducible analysis covering:
- Data quality assessment & preprocessing
- Sentiment vs profitability analysis
- Risk analysis with position ratio proxy
- Trading activity patterns
- Trader segmentation (Top/Middle/Bottom cohorts)
- Coin-level analysis & resilience scoring
- Advanced risk-adjusted metrics (Profit Factor, Sharpe-like)
- Sentiment transition analysis (Fear→Greed, Greed→Fear)
- Statistical testing (Kruskal-Wallis, Mann-Whitney U with Bonferroni correction)
- Correlation analysis
- Key insights, recommendations, and limitations

### 3. Executive Report (`Executive_Report.html`)

Print-ready HTML report with embedded charts, suitable for stakeholder presentation.

### 4. Charts (`charts/`)

15 publication-quality PNG charts generated with matplotlib/seaborn.

---

## 🔬 Methodology

1. **Data Cleaning** — Timestamp parsing, null handling, numeric type coercion
2. **Feature Engineering** — Sentiment score encoding, estimated position ratio, trade outcome labeling
3. **Merging** — Inner join on date to align trades with daily sentiment
4. **Statistical Testing** — Kruskal-Wallis H-test (non-parametric) with post-hoc Mann-Whitney U (Bonferroni corrected)
5. **Trader Segmentation** — PnL percentile ranking (Top 10% / Middle 80% / Bottom 10%)
6. **Coin Resilience Scoring** — Fear PnL ÷ |Greed PnL|

---

## ⚠️ Limitations

- **Limited time window** — Trade data spans ~5 months (Dec 2024 – Apr 2025)
- **Sentiment mismatch** — Fear & Greed Index is Bitcoin-specific; traders trade multiple coins
- **Estimated position ratio ≠ leverage** — True leverage data was not available
- **Correlation ≠ causation** — This is observational analysis
- **Survivorship bias** — Only accounts active during this period are observed

---

## 🛠️ Tech Stack

- **Python 3.10+** — pandas, numpy, scipy, matplotlib, seaborn
- **Plotly.js** — Interactive browser-based charts
- **HTML/CSS/JS** — Dashboard and executive report

---

*Analysis conducted June 2025. All code is reproducible — run `generate_all.py` with the provided datasets.*
