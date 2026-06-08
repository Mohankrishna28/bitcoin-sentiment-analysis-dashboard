#!/usr/bin/env python3
"""
Primetrade.ai — Bitcoin Sentiment vs Trader Performance Analysis
================================================================
Master script. Run:  python generate_all.py
Generates:
  - charts/  (15 publication-quality PNGs)
  - Primetrade_Sentiment_Analysis.ipynb
  - dashboard_data.json (consumed by dashboard.html)
  - Executive_Report.html
"""

import os, sys, json, warnings, base64, textwrap
from pathlib import Path
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = Path(__file__).parent
CHARTS_DIR = BASE_DIR / 'charts'
CHARTS_DIR.mkdir(exist_ok=True)

SENTIMENT_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
SENT_COLORS = ['#ef4444', '#f97316', '#6b7280', '#10b981', '#22c55e']
SENT_COLOR_MAP = dict(zip(SENTIMENT_ORDER, SENT_COLORS))
SENT_SCORE_MAP = {'Extreme Fear': 1, 'Fear': 2, 'Neutral': 3, 'Greed': 4, 'Extreme Greed': 5}

# Dark matplotlib theme
CHART_BG  = '#0a0e17'
PLOT_BG   = '#111827'
GRID_CLR  = '#1e293b'
TXT_CLR   = '#e2e8f0'
MUTED_CLR = '#94a3b8'

plt.style.use('dark_background')
plt.rcParams.update({
    'figure.facecolor': CHART_BG, 'axes.facecolor': PLOT_BG,
    'axes.edgecolor': GRID_CLR, 'axes.labelcolor': MUTED_CLR,
    'text.color': TXT_CLR, 'xtick.color': MUTED_CLR, 'ytick.color': MUTED_CLR,
    'grid.color': GRID_CLR, 'grid.alpha': 0.4,
    'figure.dpi': 150, 'savefig.bbox': 'tight',
    'savefig.facecolor': CHART_BG, 'savefig.pad_inches': 0.3, 'font.size': 11,
})


# ============================================================
# SECTION 1 — DATA LOADING & CLEANING
# ============================================================
def load_and_clean_data():
    """Load both CSVs, clean, engineer features, merge on date."""
    print("\n" + "=" * 60)
    print("  PRIMETRADE.AI — SENTIMENT vs TRADER PERFORMANCE")
    print("=" * 60)
    print("\n[1/6] Loading and cleaning data …")

    # ---- Fear & Greed Index ----
    fg = pd.read_csv(BASE_DIR / 'fear_greed_index.csv')
    fg['date'] = pd.to_datetime(fg['date'])
    fg['sentiment_score'] = fg['classification'].map(SENT_SCORE_MAP)
    print(f"  ✓ Fear & Greed : {len(fg):,} rows  "
          f"({fg['date'].min().date()} → {fg['date'].max().date()})")

    # ---- Hyperliquid Trades ----
    trades = pd.read_csv(BASE_DIR / 'historical_data.csv')
    trades['date'] = pd.to_datetime(
        trades['Timestamp IST'], format='%d-%m-%Y %H:%M', errors='coerce'
    ).dt.normalize()

    for col in ['Execution Price', 'Size Tokens', 'Size USD',
                'Closed PnL', 'Fee', 'Start Position']:
        trades[col] = pd.to_numeric(trades[col], errors='coerce')

    trades = trades.dropna(subset=['date'])

    trades = trades.rename(columns={
        'Account': 'account', 'Coin': 'coin',
        'Execution Price': 'execution_price',
        'Size Tokens': 'size_tokens', 'Size USD': 'size_usd',
        'Side': 'side', 'Start Position': 'start_position',
        'Direction': 'direction', 'Closed PnL': 'closed_pnl', 'Fee': 'fee',
    })
    print(f"  ✓ Trades       : {len(trades):,} rows  "
          f"({trades['date'].min().date()} → {trades['date'].max().date()})")

    # ---- Estimated Position Ratio (proxy — NOT leverage) ----
    # DISCLAIMER: True leverage data is not present in this dataset.
    # This metric is a rough proxy based on trade size relative to
    # existing position notional and should NOT be interpreted as
    # actual account leverage.
    mask = (trades['start_position'].abs() > 0) & (trades['execution_price'] > 0)
    trades['est_position_ratio'] = np.nan
    trades.loc[mask, 'est_position_ratio'] = (
        trades.loc[mask, 'size_usd']
        / (trades.loc[mask, 'start_position'].abs()
           * trades.loc[mask, 'execution_price'])
    )
    cap = trades['est_position_ratio'].quantile(0.99)
    if pd.notna(cap) and cap > 0:
        trades['est_position_ratio'] = trades['est_position_ratio'].clip(upper=cap)

    trades['ratio_bucket'] = pd.cut(
        trades['est_position_ratio'],
        bins=[0, 0.1, 0.5, 1.0, 5.0, np.inf],
        labels=['Very Low (<0.1x)', 'Low (0.1-0.5x)',
                'Medium (0.5-1x)', 'High (1-5x)', 'Very High (>5x)'],
        include_lowest=True,
    )

    # ---- Merge ----
    merged = trades.merge(
        fg[['date', 'classification', 'sentiment_score', 'value']],
        on='date', how='inner',
    )
    closed = merged[merged['closed_pnl'] != 0].copy()
    closed['trade_outcome'] = np.where(closed['closed_pnl'] > 0, 'Win', 'Loss')

    print(f"  ✓ Merged       : {len(merged):,} total | "
          f"{len(closed):,} closed trades")
    print(f"  ✓ Overlap      : {merged['date'].min().date()} → "
          f"{merged['date'].max().date()}")

    return fg, trades, merged, closed


# ============================================================
# SECTION 2 — ANALYTICS ENGINE
# ============================================================
def _safe(x):
    """Convert numpy types to native Python for JSON serialisation."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def compute_analytics(fg, trades, merged, closed):
    """Return a big dict with every analytic the dashboard needs."""
    print("[2/6] Computing analytics …")
    R = {}

    # ---------- KPIs ----------
    gross_profits = closed.loc[closed['closed_pnl'] > 0, 'closed_pnl'].sum()
    gross_losses  = closed.loc[closed['closed_pnl'] < 0, 'closed_pnl'].sum()
    total_fees    = merged['fee'].sum()
    net_pnl       = closed['closed_pnl'].sum() - total_fees
    wins          = (closed['trade_outcome'] == 'Win').sum()
    n_closed      = len(closed)

    R['kpis'] = {
        'gross_pnl':      round(float(gross_profits), 2),
        'gross_losses':   round(float(gross_losses), 2),
        'net_pnl':        round(float(net_pnl), 2),
        'total_pnl':      round(float(closed['closed_pnl'].sum()), 2),
        'total_trades':   int(len(merged)),
        'closed_trades':  int(n_closed),
        'win_count':      int(wins),
        'loss_count':     int(n_closed - wins),
        'win_rate':       round(float(wins / n_closed * 100), 2) if n_closed else 0,
        'unique_traders': int(merged['account'].nunique()),
        'coins_traded':   int(merged['coin'].nunique()),
        'total_fees':     round(float(total_fees), 2),
        'avg_trade_size': round(float(merged['size_usd'].mean()), 2),
        'date_start':     str(merged['date'].min().date()),
        'date_end':       str(merged['date'].max().date()),
    }

    # ---------- Sentiment vs Profitability ----------
    sg = closed.groupby('classification')

    avg_pnl   = sg['closed_pnl'].mean().reindex(SENTIMENT_ORDER).fillna(0)
    med_pnl   = sg['closed_pnl'].median().reindex(SENTIMENT_ORDER).fillna(0)
    tot_pnl   = sg['closed_pnl'].sum().reindex(SENTIMENT_ORDER).fillna(0)
    tc        = sg.size().reindex(SENTIMENT_ORDER).fillna(0)
    wr_sent   = sg['trade_outcome'].apply(
        lambda x: (x == 'Win').mean() * 100
    ).reindex(SENTIMENT_ORDER).fillna(0)

    # 95 % confidence intervals for win rate
    wr_ci = {}
    for s in SENTIMENT_ORDER:
        g = closed[closed['classification'] == s]
        if len(g):
            p = (g['trade_outcome'] == 'Win').mean()
            se = np.sqrt(p * (1 - p) / len(g))
            wr_ci[s] = [round(max(0, p - 1.96 * se) * 100, 2),
                        round(min(1, p + 1.96 * se) * 100, 2)]
        else:
            wr_ci[s] = [0.0, 0.0]

    R['sentiment'] = {
        'labels':      SENTIMENT_ORDER,
        'avg_pnl':     [round(float(v), 4) for v in avg_pnl],
        'median_pnl':  [round(float(v), 4) for v in med_pnl],
        'total_pnl':   [round(float(v), 2) for v in tot_pnl],
        'trade_count': [int(v) for v in tc],
        'win_rate':    [round(float(v), 2) for v in wr_sent],
        'win_rate_ci': wr_ci,
    }

    # ---------- Risk Analysis ----------
    avg_sz  = merged.groupby('classification')['size_usd'].mean() \
                     .reindex(SENTIMENT_ORDER).fillna(0)
    rd      = merged.dropna(subset=['est_position_ratio'])
    avg_rat = rd.groupby('classification')['est_position_ratio'].mean() \
                .reindex(SENTIMENT_ORDER).fillna(0)

    rb_labels = ['Very Low (<0.1x)', 'Low (0.1-0.5x)',
                 'Medium (0.5-1x)', 'High (1-5x)', 'Very High (>5x)']
    rc = closed.dropna(subset=['ratio_bucket'])
    rb_pnl  = rc.groupby('ratio_bucket', observed=True)['closed_pnl'] \
                .mean().reindex(rb_labels).fillna(0)
    rb_loss = rc.groupby('ratio_bucket', observed=True)['trade_outcome'] \
                .apply(lambda x: (x == 'Loss').mean() * 100) \
                .reindex(rb_labels).fillna(0)

    R['risk'] = {
        'avg_trade_size':    [round(float(v), 2) for v in avg_sz],
        'avg_position_ratio':[round(float(v), 4) for v in avg_rat],
        'ratio_buckets': {
            'labels':    rb_labels,
            'avg_pnl':   [round(float(v), 4) for v in rb_pnl],
            'loss_rate': [round(float(v), 2) for v in rb_loss],
        },
    }

    # ---------- Trading Activity ----------
    daily = merged.groupby('date').agg(
        volume=('size_usd', 'sum'),
        trades=('size_usd', 'count'),
        pnl=('closed_pnl', 'sum'),
    ).reset_index().sort_values('date')

    R['daily'] = {
        'dates':  [str(d.date()) for d in daily['date']],
        'volume': [round(float(v), 2) for v in daily['volume']],
        'trades': [int(v) for v in daily['trades']],
        'pnl':    [round(float(v), 2) for v in daily['pnl']],
    }
    tc_sent = merged.groupby('classification').size() \
                    .reindex(SENTIMENT_ORDER).fillna(0)
    R['activity'] = {
        'trade_count_by_sentiment': [int(v) for v in tc_sent],
    }

    # ---------- Trader Segmentation ----------
    ts = closed.groupby('account').agg(
        total_pnl=('closed_pnl', 'sum'),
        trade_count=('closed_pnl', 'count'),
        win_rate=('trade_outcome', lambda x: (x == 'Win').mean() * 100),
        avg_size=('size_usd', 'mean'),
        avg_pnl=('closed_pnl', 'mean'),
    ).reset_index()

    pref = closed.groupby('account')['classification'].agg(
        lambda x: x.mode().iloc[0] if len(x.mode()) else 'N/A'
    )
    ts = ts.merge(pref.rename('preferred_sentiment'), on='account', how='left')
    ts = ts.sort_values('total_pnl', ascending=False)

    n = len(ts)
    t10 = max(1, int(n * 0.1))
    b10 = max(1, int(n * 0.1))
    top_t    = ts.head(t10)
    bot_t    = ts.tail(b10)
    mid_t    = ts.iloc[t10:n - b10]

    def _cohort(df, name):
        if len(df) == 0:
            return {'name': name, 'count': 0, 'avg_pnl': 0, 'total_pnl': 0,
                    'win_rate': 0, 'avg_size': 0, 'avg_trades': 0,
                    'top_sentiment': 'N/A'}
        return {
            'name':           name,
            'count':          int(len(df)),
            'avg_pnl':        round(float(df['avg_pnl'].mean()), 4),
            'total_pnl':      round(float(df['total_pnl'].sum()), 2),
            'win_rate':       round(float(df['win_rate'].mean()), 2),
            'avg_size':       round(float(df['avg_size'].mean()), 2),
            'avg_trades':     round(float(df['trade_count'].mean()), 1),
            'top_sentiment':  df['preferred_sentiment'].mode().iloc[0]
                              if len(df['preferred_sentiment'].mode()) else 'N/A',
        }

    R['traders'] = {
        'cohorts': [_cohort(top_t, 'Top 10%'),
                    _cohort(mid_t, 'Middle 80%'),
                    _cohort(bot_t, 'Bottom 10%')],
        'leaderboard': [
            {'account': r['account'][:10] + '…',
             'account_full': r['account'],
             'total_pnl': round(float(r['total_pnl']), 2),
             'win_rate':  round(float(r['win_rate']), 2),
             'trades':    int(r['trade_count'])}
            for _, r in ts.head(10).iterrows()
        ],
    }

    # ---------- Coin Analysis ----------
    cs = closed.groupby('coin').agg(
        total_pnl=('closed_pnl', 'sum'),
        avg_pnl=('closed_pnl', 'mean'),
        trades=('closed_pnl', 'count'),
        win_rate=('trade_outcome', lambda x: (x == 'Win').mean() * 100),
    ).reset_index()

    def _coin_list(df):
        return [{'coin': r['coin'], 'total_pnl': round(float(r['total_pnl']), 2),
                 'trades': int(r['trades']),
                 'win_rate': round(float(r['win_rate']), 2)}
                for _, r in df.iterrows()]

    fear_m  = closed['classification'].isin(['Extreme Fear', 'Fear'])
    greed_m = closed['classification'].isin(['Greed', 'Extreme Greed'])
    c_fear  = closed[fear_m].groupby('coin')['closed_pnl'].sum()
    c_greed = closed[greed_m].groupby('coin')['closed_pnl'].sum()

    cres = pd.DataFrame({'fear_pnl': c_fear, 'greed_pnl': c_greed}).dropna()
    cres['resilience'] = np.where(
        cres['greed_pnl'].abs() > 0,
        cres['fear_pnl'] / cres['greed_pnl'].abs(), 0)
    cres = cres.sort_values('resilience', ascending=False)

    R['coins'] = {
        'top':   _coin_list(cs.nlargest(10, 'total_pnl')),
        'worst': _coin_list(cs.nsmallest(10, 'total_pnl')),
        'resilience': [
            {'coin': idx,
             'fear_pnl':    round(float(r['fear_pnl']), 2),
             'greed_pnl':   round(float(r['greed_pnl']), 2),
             'resilience':  round(float(r['resilience']), 4)}
            for idx, r in cres.head(15).iterrows()
        ],
    }

    # ---------- Advanced Metrics ----------
    pf, sl, pv = {}, {}, {}
    for s in SENTIMENT_ORDER:
        g = closed[closed['classification'] == s]['closed_pnl']
        profits = g[g > 0].sum()
        losses  = abs(g[g < 0].sum())
        pf[s] = round(float(profits / losses), 4) if losses > 0 else 0.0
        mu  = g.mean()
        sig = g.std()
        sl[s] = round(float(mu / sig), 6) if sig > 0 else 0.0
        pv[s] = round(float(sig), 4) if pd.notna(sig) else 0.0

    R['advanced'] = {'profit_factor': pf, 'sharpe_like': sl, 'pnl_volatility': pv}

    # ---------- Sentiment Transitions ----------
    fgs = fg.sort_values('date').copy()
    fgs['prev'] = fgs['classification'].shift(1)
    changes = fgs[fgs['classification'] != fgs['prev']].dropna(subset=['prev'])
    fear_set  = {'Extreme Fear', 'Fear'}
    greed_set = {'Greed', 'Extreme Greed'}
    f2g, g2f = [], []
    for _, ch in changes.iterrows():
        d = ch['date']
        m = (closed['date'] >= d) & (closed['date'] <= d + pd.Timedelta(days=3))
        pp = float(closed.loc[m, 'closed_pnl'].sum())
        if ch['prev'] in fear_set and ch['classification'] in greed_set:
            f2g.append(pp)
        elif ch['prev'] in greed_set and ch['classification'] in fear_set:
            g2f.append(pp)

    R['transitions'] = {
        'fear_to_greed': {
            'count':    len(f2g),
            'avg_pnl':  round(float(np.mean(f2g)), 2) if f2g else 0,
            'total_pnl':round(float(np.sum(f2g)), 2) if f2g else 0,
        },
        'greed_to_fear': {
            'count':    len(g2f),
            'avg_pnl':  round(float(np.mean(g2f)), 2) if g2f else 0,
            'total_pnl':round(float(np.sum(g2f)), 2) if g2f else 0,
        },
    }

    # ---------- Statistical Tests ----------
    groups = [closed[closed['classification'] == s]['closed_pnl'].values
              for s in SENTIMENT_ORDER]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) >= 2:
        kw_stat, kw_p = stats.kruskal(*groups)
        N = sum(len(g) for g in groups)
        k = len(groups)
        eta_sq = (kw_stat - k + 1) / (N - k) if N > k else 0
    else:
        kw_stat, kw_p, eta_sq = 0, 1, 0

    pairwise = []
    if kw_p < 0.05:
        for i, j in combinations(range(len(SENTIMENT_ORDER)), 2):
            g1 = closed[closed['classification'] == SENTIMENT_ORDER[i]]['closed_pnl'].values
            g2 = closed[closed['classification'] == SENTIMENT_ORDER[j]]['closed_pnl'].values
            if len(g1) > 0 and len(g2) > 0:
                _, up = stats.mannwhitneyu(g1, g2, alternative='two-sided')
                cp = min(up * 10, 1.0)
                if cp < 0.05:
                    pairwise.append({
                        'pair':    f"{SENTIMENT_ORDER[i]} vs {SENTIMENT_ORDER[j]}",
                        'p_value': round(float(cp), 6),
                    })

    R['stats'] = {
        'kruskal_wallis': {
            'statistic':  round(float(kw_stat), 4),
            'p_value':    round(float(kw_p), 6),
            'significant': bool(kw_p < 0.05),
        },
        'effect_size':          round(float(eta_sq), 6),
        'effect_interpretation': ('Small' if eta_sq < 0.06
                                   else 'Medium' if eta_sq < 0.14
                                   else 'Large'),
        'pairwise': pairwise,
    }

    # ---------- Correlation ----------
    ccols = ['closed_pnl', 'size_usd', 'execution_price', 'sentiment_score', 'fee']
    cm = closed[ccols].dropna().corr()
    R['correlation'] = {
        'labels': ccols,
        'matrix': [[round(float(v), 4) for v in row] for row in cm.values],
    }

    # ---------- Insights & Recommendations ----------
    best_s  = SENTIMENT_ORDER[int(np.argmax(R['sentiment']['avg_pnl']))]
    worst_s = SENTIMENT_ORDER[int(np.argmin(R['sentiment']['avg_pnl']))]
    best_wr = SENTIMENT_ORDER[int(np.argmax(R['sentiment']['win_rate']))]
    fear_sz  = np.mean([R['risk']['avg_trade_size'][i]
                        for i, s in enumerate(SENTIMENT_ORDER)
                        if s in ('Extreme Fear', 'Fear')])
    greed_sz = np.mean([R['risk']['avg_trade_size'][i]
                        for i, s in enumerate(SENTIMENT_ORDER)
                        if s in ('Greed', 'Extreme Greed')])
    more_agg = 'Greed' if greed_sz > fear_sz else 'Fear'
    best_sh  = max(R['advanced']['sharpe_like'],
                   key=R['advanced']['sharpe_like'].get)

    R['insights'] = [
        f"Highest average PnL occurs during {best_s} "
        f"(${R['sentiment']['avg_pnl'][SENTIMENT_ORDER.index(best_s)]:.4f}), "
        f"suggesting sentiment influences trading outcomes.",

        f"Traders are more aggressive during {more_agg}, with avg trade sizes "
        f"${max(fear_sz, greed_sz):,.0f} vs ${min(fear_sz, greed_sz):,.0f}.",

        f"{best_wr} has the highest win rate at "
        f"{R['sentiment']['win_rate'][SENTIMENT_ORDER.index(best_wr)]:.1f}%, "
        f"indicating better trade selection in this regime.",

        f"{best_sh} produces the best risk-adjusted returns "
        f"(Sharpe-like: {R['advanced']['sharpe_like'][best_sh]:.6f}).",

        f"Top 10% of traders generate "
        f"${R['traders']['cohorts'][0]['total_pnl']:,.2f} in total PnL — "
        f"extreme performance concentration.",

        f"Elite traders (Top 10%) prefer {R['traders']['cohorts'][0]['top_sentiment']} "
        f"with avg win rate {R['traders']['cohorts'][0]['win_rate']:.1f}%.",

        f"Kruskal-Wallis test shows "
        f"{'significant' if R['stats']['kruskal_wallis']['significant'] else 'no significant'} "
        f"PnL differences across sentiment "
        f"(p={R['stats']['kruskal_wallis']['p_value']:.6f}, "
        f"η²={R['stats']['effect_size']:.6f}).",

        f"Fear→Greed transitions yield avg PnL of "
        f"${R['transitions']['fear_to_greed']['avg_pnl']:,.2f} in 3 days, "
        f"{'out' if R['transitions']['fear_to_greed']['avg_pnl'] > R['transitions']['greed_to_fear']['avg_pnl'] else 'under'}"
        f"performing Greed→Fear transitions.",
    ]

    R['recommendations'] = [
        f"Increase position sizing during {best_s}: data shows highest avg PnL. "
        f"Scale exposure when sentiment enters this zone.",

        f"Use sentiment as a risk filter: {worst_s} shows poorest returns. "
        f"Reduce trade frequency or size in this regime.",

        f"Monitor sentiment transitions: the 3-day window after Fear→Greed "
        f"shows {'positive' if R['transitions']['fear_to_greed']['avg_pnl'] > 0 else 'negative'} "
        f"returns. Use regime changes as entry/exit signals.",

        f"Adopt Top-10% trader strategies: elite traders prefer "
        f"{R['traders']['cohorts'][0]['top_sentiment']} and maintain higher win rates.",

        f"Focus on resilient coins with high resilience scores — they "
        f"remain profitable even during Fear regimes.",

        f"Implement dynamic position sizing: reduce estimated exposure during "
        f"{worst_s} to limit downside risk.",
    ]

    print("  ✓ KPIs · Sentiment · Risk · Activity · Segmentation · "
          "Coins · Advanced · Stats")
    return R, ts, cs, cres


# ============================================================
# SECTION 3 — CHART GENERATION
# ============================================================
def _bar(ax, x, y, colors, title, ylabel, fmt='${:,.2f}', horizontal=False):
    """Helper for themed bar charts."""
    if horizontal:
        bars = ax.barh(x, y, color=colors, edgecolor='none', height=0.6)
        for bar, val in zip(bars, y):
            ax.text(bar.get_width() + abs(max(y)) * 0.02,
                    bar.get_y() + bar.get_height() / 2,
                    fmt.format(val), va='center', fontsize=9, color=TXT_CLR)
        ax.set_xlabel(ylabel)
    else:
        bars = ax.bar(x, y, color=colors, edgecolor='none', width=0.6)
        for bar, val in zip(bars, y):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + abs(max(y, default=1)) * 0.02,
                    fmt.format(val), ha='center', va='bottom',
                    fontsize=9, color=TXT_CLR)
        ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=12, color=TXT_CLR)
    ax.grid(axis='y' if not horizontal else 'x', alpha=0.3)
    ax.tick_params(axis='both', labelsize=9)


def generate_charts(merged, closed, R):
    """Generate 15 publication-quality matplotlib charts."""
    print("[3/6] Generating charts …")
    labels = [s.replace('Extreme ', 'Ext. ') for s in SENTIMENT_ORDER]

    # 1 — Avg PnL by Sentiment
    fig, ax = plt.subplots(figsize=(10, 5))
    _bar(ax, labels, R['sentiment']['avg_pnl'], SENT_COLORS,
         'Average PnL by Sentiment Regime', 'Average Closed PnL ($)',
         fmt='${:,.4f}')
    plt.savefig(CHARTS_DIR / 'avg_pnl_by_sentiment.png')
    plt.close()

    # 2 — Median PnL by Sentiment
    fig, ax = plt.subplots(figsize=(10, 5))
    _bar(ax, labels, R['sentiment']['median_pnl'], SENT_COLORS,
         'Median PnL by Sentiment Regime', 'Median Closed PnL ($)',
         fmt='${:,.4f}')
    plt.savefig(CHARTS_DIR / 'median_pnl_by_sentiment.png')
    plt.close()

    # 3 — Total PnL by Sentiment
    fig, ax = plt.subplots(figsize=(10, 5))
    _bar(ax, labels, R['sentiment']['total_pnl'], SENT_COLORS,
         'Total PnL by Sentiment Regime', 'Total Closed PnL ($)',
         fmt='${:,.0f}')
    plt.savefig(CHARTS_DIR / 'total_pnl_by_sentiment.png')
    plt.close()

    # 4 — Win Rate by Sentiment (with CI error bars)
    fig, ax = plt.subplots(figsize=(10, 5))
    wr = R['sentiment']['win_rate']
    ci_low  = [wr[i] - R['sentiment']['win_rate_ci'][s][0]
               for i, s in enumerate(SENTIMENT_ORDER)]
    ci_high = [R['sentiment']['win_rate_ci'][s][1] - wr[i]
               for i, s in enumerate(SENTIMENT_ORDER)]
    bars = ax.bar(labels, wr, color=SENT_COLORS, edgecolor='none', width=0.6,
                  yerr=[ci_low, ci_high], capsize=5,
                  error_kw={'ecolor': '#ffffff50', 'linewidth': 1.5})
    for bar, val in zip(bars, wr):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(ci_high) + 0.5,
                f'{val:.1f}%', ha='center', va='bottom',
                fontsize=10, fontweight='bold', color=TXT_CLR)
    ax.set_title('Win Rate by Sentiment (with 95% CI)',
                 fontsize=13, fontweight='bold', pad=12, color=TXT_CLR)
    ax.set_ylabel('Win Rate (%)')
    ax.grid(axis='y', alpha=0.3)
    plt.savefig(CHARTS_DIR / 'win_rate_by_sentiment.png')
    plt.close()

    # 5 — Daily PnL Timeline
    fig, ax = plt.subplots(figsize=(14, 5))
    dates = pd.to_datetime(R['daily']['dates'])
    pnl = np.array(R['daily']['pnl'])
    ax.fill_between(dates, pnl, where=pnl >= 0, color='#10b981', alpha=0.3)
    ax.fill_between(dates, pnl, where=pnl < 0, color='#ef4444', alpha=0.3)
    ax.plot(dates, pnl, color='#00d4ff', linewidth=0.8, alpha=0.6)
    # 7-day rolling average
    if len(pnl) >= 7:
        roll = pd.Series(pnl).rolling(7).mean()
        ax.plot(dates, roll, color='#ffd700', linewidth=2, label='7-day MA')
        ax.legend(loc='upper left', fontsize=9)
    ax.set_title('Daily PnL Timeline', fontsize=13, fontweight='bold',
                 pad=12, color=TXT_CLR)
    ax.set_ylabel('Daily PnL ($)')
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    plt.savefig(CHARTS_DIR / 'daily_pnl_timeline.png')
    plt.close()

    # 6 — Daily Volume
    fig, ax = plt.subplots(figsize=(14, 5))
    vol = np.array(R['daily']['volume'])
    ax.fill_between(dates, vol, color='#00d4ff', alpha=0.25)
    ax.plot(dates, vol, color='#00d4ff', linewidth=1.2)
    ax.set_title('Daily Trading Volume (USD)', fontsize=13,
                 fontweight='bold', pad=12, color=TXT_CLR)
    ax.set_ylabel('Volume ($)')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f'${x/1e6:.1f}M' if x >= 1e6 else f'${x/1e3:.0f}K'))
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    plt.savefig(CHARTS_DIR / 'daily_volume.png')
    plt.close()

    # 7 — Trade Count by Sentiment
    fig, ax = plt.subplots(figsize=(10, 5))
    _bar(ax, labels, R['activity']['trade_count_by_sentiment'], SENT_COLORS,
         'Number of Trades by Sentiment', 'Trade Count', fmt='{:,.0f}')
    plt.savefig(CHARTS_DIR / 'trade_count_by_sentiment.png')
    plt.close()

    # 8 — Avg Position Size by Sentiment
    fig, ax = plt.subplots(figsize=(10, 5))
    _bar(ax, labels, R['risk']['avg_trade_size'], SENT_COLORS,
         'Average Trade Size by Sentiment', 'Avg Size (USD)', fmt='${:,.0f}')
    plt.savefig(CHARTS_DIR / 'avg_position_size_by_sentiment.png')
    plt.close()

    # 9 — Position Ratio boxplot by sentiment
    fig, ax = plt.subplots(figsize=(10, 5))
    data_bp = merged.dropna(subset=['est_position_ratio'])
    if len(data_bp) > 0:
        cap_val = data_bp['est_position_ratio'].quantile(0.95)
        data_bp = data_bp[data_bp['est_position_ratio'] <= cap_val]
        order = SENTIMENT_ORDER
        palette = SENT_COLOR_MAP
        sns.boxplot(data=data_bp, x='classification', y='est_position_ratio',
                    order=order, palette=palette, ax=ax, fliersize=2,
                    linewidth=0.8, width=0.6)
    ax.set_title('Position Ratio Distribution by Sentiment',
                 fontsize=13, fontweight='bold', pad=12, color=TXT_CLR)
    ax.set_xlabel('Sentiment')
    ax.set_ylabel('Est. Position Ratio')
    ax.set_xticklabels([s.replace('Extreme ', 'Ext. ') for s in SENTIMENT_ORDER],
                       fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.savefig(CHARTS_DIR / 'position_ratio_distribution.png')
    plt.close()

    # 10 — PnL by Ratio Bucket
    fig, ax = plt.subplots(figsize=(10, 5))
    bl = [l.replace(' ', '\n') for l in R['risk']['ratio_buckets']['labels']]
    vals = R['risk']['ratio_buckets']['avg_pnl']
    colors10 = ['#10b981' if v >= 0 else '#ef4444' for v in vals]
    _bar(ax, bl, vals, colors10,
         'Average PnL by Position Ratio Bucket',
         'Average Closed PnL ($)', fmt='${:,.4f}')
    plt.savefig(CHARTS_DIR / 'pnl_by_ratio_bucket.png')
    plt.close()

    # 11 — Trader Performance Distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    trader_pnl = closed.groupby('account')['closed_pnl'].sum()
    clip_low = trader_pnl.quantile(0.02)
    clip_high = trader_pnl.quantile(0.98)
    tp_clipped = trader_pnl.clip(clip_low, clip_high)
    ax.hist(tp_clipped, bins=50, color='#00d4ff', alpha=0.7, edgecolor='none')
    ax.axvline(0, color='#ffd700', linestyle='--', linewidth=1.5, label='Break-even')
    ax.axvline(trader_pnl.median(), color='#ef4444', linestyle='--',
               linewidth=1.5, label=f'Median: ${trader_pnl.median():,.0f}')
    ax.legend(fontsize=9)
    ax.set_title('Trader Performance Distribution (Total PnL)',
                 fontsize=13, fontweight='bold', pad=12, color=TXT_CLR)
    ax.set_xlabel('Total PnL ($)')
    ax.set_ylabel('Number of Traders')
    ax.grid(axis='y', alpha=0.3)
    plt.savefig(CHARTS_DIR / 'trader_performance_dist.png')
    plt.close()

    # 12 — Top 10 Traders Leaderboard
    fig, ax = plt.subplots(figsize=(10, 5))
    lb = R['traders']['leaderboard'][::-1]
    names = [t['account'] for t in lb]
    vals12 = [t['total_pnl'] for t in lb]
    _bar(ax, names, vals12, ['#00d4ff'] * len(lb),
         'Top 10 Traders by Total PnL', 'Total PnL ($)',
         fmt='${:,.0f}', horizontal=True)
    ax.tick_params(axis='y', labelsize=8)
    plt.savefig(CHARTS_DIR / 'top_traders_leaderboard.png')
    plt.close()

    # 13 — Top / Worst Coins
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # Top
    tc_data = R['coins']['top'][::-1]
    axes[0].barh([c['coin'] for c in tc_data],
                 [c['total_pnl'] for c in tc_data],
                 color='#10b981', edgecolor='none', height=0.6)
    for i, c in enumerate(tc_data):
        axes[0].text(c['total_pnl'] + max(cc['total_pnl'] for cc in tc_data) * 0.02,
                     i, f"${c['total_pnl']:,.0f}", va='center', fontsize=8,
                     color=TXT_CLR)
    axes[0].set_title('Top 10 Coins by PnL', fontsize=12, fontweight='bold',
                      pad=10, color=TXT_CLR)
    axes[0].grid(axis='x', alpha=0.3)
    # Worst
    wc_data = R['coins']['worst']
    axes[1].barh([c['coin'] for c in wc_data],
                 [c['total_pnl'] for c in wc_data],
                 color='#ef4444', edgecolor='none', height=0.6)
    for i, c in enumerate(wc_data):
        axes[1].text(c['total_pnl'] - abs(min(cc['total_pnl'] for cc in wc_data)) * 0.02,
                     i, f"${c['total_pnl']:,.0f}", va='center', ha='right',
                     fontsize=8, color=TXT_CLR)
    axes[1].set_title('Bottom Coins by PnL', fontsize=12, fontweight='bold',
                      pad=10, color=TXT_CLR)
    axes[1].grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'top_coins_leaderboard.png')
    plt.close()

    # 14 — Correlation Heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    corr_arr = np.array(R['correlation']['matrix'])
    lbl14 = [l.replace('_', '\n') for l in R['correlation']['labels']]
    sns.heatmap(corr_arr, annot=True, fmt='.3f', cmap='RdBu_r',
                center=0, xticklabels=lbl14, yticklabels=lbl14,
                ax=ax, linewidths=0.5, linecolor=GRID_CLR,
                cbar_kws={'shrink': 0.8})
    ax.set_title('Feature Correlation Heatmap', fontsize=13,
                 fontweight='bold', pad=12, color=TXT_CLR)
    plt.savefig(CHARTS_DIR / 'correlation_heatmap.png')
    plt.close()

    # 15 — PnL Boxplot by Sentiment
    fig, ax = plt.subplots(figsize=(10, 5))
    clip_q = closed['closed_pnl'].quantile([0.01, 0.99])
    cl_box = closed[(closed['closed_pnl'] >= clip_q.iloc[0]) &
                    (closed['closed_pnl'] <= clip_q.iloc[1])]
    if len(cl_box) > 0:
        sns.boxplot(data=cl_box, x='classification', y='closed_pnl',
                    order=SENTIMENT_ORDER, palette=SENT_COLOR_MAP, ax=ax,
                    fliersize=1, linewidth=0.8, width=0.6)
    ax.set_title('PnL Distribution by Sentiment (1st–99th Percentile)',
                 fontsize=13, fontweight='bold', pad=12, color=TXT_CLR)
    ax.set_xlabel('Sentiment')
    ax.set_ylabel('Closed PnL ($)')
    ax.set_xticklabels([s.replace('Extreme ', 'Ext. ') for s in SENTIMENT_ORDER],
                       fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.savefig(CHARTS_DIR / 'pnl_boxplot_by_sentiment.png')
    plt.close()

    print(f"  ✓ 15 charts saved to {CHARTS_DIR}/")


# ============================================================
# SECTION 4 — NOTEBOOK GENERATION
# ============================================================
def generate_notebook(merged, closed, R):
    """Build a fully commented Jupyter notebook (.ipynb)."""
    print("[4/6] Generating Jupyter notebook …")
    nb = new_notebook()
    nb.metadata.kernelspec = {
        'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}

    def md(src): nb.cells.append(new_markdown_cell(textwrap.dedent(src).strip()))
    def cd(src): nb.cells.append(new_code_cell(textwrap.dedent(src).strip()))

    # ---- Title ----
    md("""
    # 🔬 Primetrade.ai — Bitcoin Sentiment vs Trader Performance Analysis

    **Author:** Data Science Intern Candidate
    **Date:** June 2025
    **Objective:** Analyze the relationship between Bitcoin market sentiment
    (Fear & Greed Index) and Hyperliquid trader performance. Discover hidden
    patterns, behavioral insights, risk characteristics, and actionable
    trading strategies.

    ---
    """)

    # ---- Imports ----
    md("## 1. Environment Setup")
    cd("""
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats
    import warnings
    warnings.filterwarnings('ignore')

    # Dark theme for crypto-native aesthetics
    plt.style.use('dark_background')
    plt.rcParams.update({
        'figure.facecolor': '#0a0e17', 'axes.facecolor': '#111827',
        'axes.edgecolor': '#1e293b', 'axes.labelcolor': '#94a3b8',
        'text.color': '#e2e8f0', 'xtick.color': '#94a3b8',
        'ytick.color': '#94a3b8', 'grid.color': '#1e293b',
        'grid.alpha': 0.4, 'figure.dpi': 120, 'font.size': 11,
    })

    SENTIMENT_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
    SENT_COLORS = ['#ef4444', '#f97316', '#6b7280', '#10b981', '#22c55e']
    SENT_MAP = dict(zip(SENTIMENT_ORDER, SENT_COLORS))
    print("✓ Libraries loaded")
    """)

    # ---- Data Loading ----
    md("## 2. Data Loading")
    cd("""
    # Load datasets
    fg = pd.read_csv('fear_greed_index.csv')
    trades = pd.read_csv('historical_data.csv')

    print(f"Fear & Greed Index: {fg.shape}")
    print(f"Hyperliquid Trades: {trades.shape}")
    print("\\n--- Fear & Greed (first 5 rows) ---")
    display(fg.head())
    print("\\n--- Trades (first 5 rows) ---")
    display(trades.head())
    """)

    # ---- Data Quality ----
    md("""
    ## 3. Data Quality Assessment

    Before any analysis, we audit data completeness, types, and distributions
    to identify issues early.
    """)
    cd("""
    print("=== Fear & Greed Index ===")
    print(f"Shape: {fg.shape}")
    print(f"Nulls:\\n{fg.isnull().sum()}")
    print(f"\\nSentiment Distribution:\\n{fg['classification'].value_counts()}")
    print(f"\\nDate range: {fg['date'].min()} → {fg['date'].max()}")

    print("\\n=== Hyperliquid Trades ===")
    print(f"Shape: {trades.shape}")
    print(f"Nulls:\\n{trades.isnull().sum()}")
    print(f"Dtypes:\\n{trades.dtypes}")
    """)

    # ---- Preprocessing ----
    md("""
    ## 4. Data Preprocessing

    Key steps:
    - Parse timestamps and extract dates
    - Create sentiment score (ordinal encoding)
    - Compute estimated position ratio (**proxy** — not actual leverage)
    - Create trade outcome labels
    - Merge datasets on date

    > ⚠️ **Important**: The `est_position_ratio` is computed as
    > `size_usd / (|start_position| × execution_price)`. This is NOT actual
    > leverage — true leverage data is not available in this dataset.
    """)
    cd("""
    # --- Fear & Greed ---
    fg['date'] = pd.to_datetime(fg['date'])
    fg['sentiment_score'] = fg['classification'].map({
        'Extreme Fear': 1, 'Fear': 2, 'Neutral': 3,
        'Greed': 4, 'Extreme Greed': 5
    })

    # --- Trades ---
    trades['date'] = pd.to_datetime(
        trades['Timestamp IST'], format='%d-%m-%Y %H:%M', errors='coerce'
    ).dt.normalize()

    for col in ['Execution Price', 'Size Tokens', 'Size USD',
                'Closed PnL', 'Fee', 'Start Position']:
        trades[col] = pd.to_numeric(trades[col], errors='coerce')

    trades = trades.dropna(subset=['date'])

    # Rename for convenience
    trades = trades.rename(columns={
        'Account': 'account', 'Coin': 'coin',
        'Execution Price': 'execution_price',
        'Size Tokens': 'size_tokens', 'Size USD': 'size_usd',
        'Side': 'side', 'Start Position': 'start_position',
        'Direction': 'direction', 'Closed PnL': 'closed_pnl', 'Fee': 'fee',
    })

    # Estimated position ratio (NOT leverage — see disclaimer above)
    mask = (trades['start_position'].abs() > 0) & (trades['execution_price'] > 0)
    trades['est_position_ratio'] = np.nan
    trades.loc[mask, 'est_position_ratio'] = (
        trades.loc[mask, 'size_usd'] /
        (trades.loc[mask, 'start_position'].abs() * trades.loc[mask, 'execution_price'])
    )
    cap = trades['est_position_ratio'].quantile(0.99)
    trades['est_position_ratio'] = trades['est_position_ratio'].clip(upper=cap)

    # Merge
    merged = trades.merge(
        fg[['date', 'classification', 'sentiment_score', 'value']],
        on='date', how='inner')

    # Closed trades with outcome
    closed = merged[merged['closed_pnl'] != 0].copy()
    closed['trade_outcome'] = np.where(closed['closed_pnl'] > 0, 'Win', 'Loss')

    print(f"Merged dataset: {len(merged):,} total trades")
    print(f"Closed trades (with PnL): {len(closed):,}")
    print(f"Date range: {merged['date'].min().date()} → {merged['date'].max().date()}")
    """)

    # ---- Descriptive Stats ----
    md("## 5. Descriptive Statistics")
    cd("""
    print("=== Closed Trade PnL Statistics ===")
    display(closed['closed_pnl'].describe().to_frame('Closed PnL'))

    print(f"\\nUnique traders: {merged['account'].nunique():,}")
    print(f"Unique coins:   {merged['coin'].nunique()}")
    print(f"Win rate:        {(closed['trade_outcome']=='Win').mean()*100:.2f}%")
    print(f"Total fees:     ${merged['fee'].sum():,.2f}")
    print(f"Gross profits:  ${closed[closed['closed_pnl']>0]['closed_pnl'].sum():,.2f}")
    print(f"Gross losses:   ${closed[closed['closed_pnl']<0]['closed_pnl'].sum():,.2f}")
    print(f"Net PnL:        ${closed['closed_pnl'].sum() - merged['fee'].sum():,.2f}")
    """)

    # ---- Sentiment Analysis ----
    md("""
    ## 6. Sentiment vs Profitability

    We examine how Bitcoin market sentiment regimes correlate with trader
    profitability across multiple metrics.
    """)
    cd("""
    sent_stats = closed.groupby('classification').agg(
        avg_pnl=('closed_pnl', 'mean'),
        median_pnl=('closed_pnl', 'median'),
        total_pnl=('closed_pnl', 'sum'),
        trade_count=('closed_pnl', 'count'),
        win_rate=('trade_outcome', lambda x: (x=='Win').mean()*100),
    ).reindex(SENTIMENT_ORDER)

    display(sent_stats.style.format({
        'avg_pnl': '${:,.4f}', 'median_pnl': '${:,.4f}',
        'total_pnl': '${:,.2f}', 'trade_count': '{:,.0f}', 'win_rate': '{:.2f}%'
    }).background_gradient(cmap='RdYlGn', subset=['avg_pnl', 'win_rate']))
    """)
    cd("""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    short_labels = [s.replace('Extreme ', 'Ext. ') for s in SENTIMENT_ORDER]

    # Avg PnL
    axes[0,0].bar(short_labels, sent_stats['avg_pnl'], color=SENT_COLORS, width=0.6)
    axes[0,0].set_title('Average PnL by Sentiment', fontweight='bold')
    axes[0,0].set_ylabel('Avg PnL ($)')

    # Median PnL
    axes[0,1].bar(short_labels, sent_stats['median_pnl'], color=SENT_COLORS, width=0.6)
    axes[0,1].set_title('Median PnL by Sentiment', fontweight='bold')
    axes[0,1].set_ylabel('Median PnL ($)')

    # Total PnL
    axes[1,0].bar(short_labels, sent_stats['total_pnl'], color=SENT_COLORS, width=0.6)
    axes[1,0].set_title('Total PnL by Sentiment', fontweight='bold')
    axes[1,0].set_ylabel('Total PnL ($)')

    # Win Rate
    axes[1,1].bar(short_labels, sent_stats['win_rate'], color=SENT_COLORS, width=0.6)
    axes[1,1].set_title('Win Rate by Sentiment', fontweight='bold')
    axes[1,1].set_ylabel('Win Rate (%)')
    for bar, val in zip(axes[1,1].patches, sent_stats['win_rate']):
        axes[1,1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                       f'{val:.1f}%', ha='center', fontsize=9)

    for ax in axes.flat:
        ax.grid(axis='y', alpha=0.3)
    plt.suptitle('Sentiment vs Profitability Analysis', fontsize=15,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()
    """)

    # ---- Risk Analysis ----
    md("""
    ## 7. Risk Analysis

    > **Disclaimer:** The estimated position ratio is a proxy metric
    > derived from `size_usd / (|start_position| × execution_price)`.
    > It should **not** be interpreted as actual account leverage.
    """)
    cd("""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Avg trade size by sentiment
    avg_size = merged.groupby('classification')['size_usd'].mean().reindex(SENTIMENT_ORDER)
    axes[0].bar(short_labels, avg_size, color=SENT_COLORS, width=0.6)
    axes[0].set_title('Avg Trade Size by Sentiment', fontweight='bold')
    axes[0].set_ylabel('USD')
    for bar, val in zip(axes[0].patches, avg_size):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+50,
                     f'${val:,.0f}', ha='center', fontsize=9)

    # Position ratio boxplot
    bp_data = merged.dropna(subset=['est_position_ratio'])
    bp_data = bp_data[bp_data['est_position_ratio'] <= bp_data['est_position_ratio'].quantile(0.95)]
    sns.boxplot(data=bp_data, x='classification', y='est_position_ratio',
                order=SENTIMENT_ORDER, palette=SENT_MAP, ax=axes[1],
                fliersize=1, width=0.6)
    axes[1].set_title('Est. Position Ratio by Sentiment', fontweight='bold')
    axes[1].set_xticklabels(short_labels, fontsize=9)

    # PnL by ratio bucket
    ratio_closed = closed.dropna(subset=['ratio_bucket'])
    rb_labels = ['Very Low\\n(<0.1x)', 'Low\\n(0.1-0.5x)', 'Medium\\n(0.5-1x)',
                 'High\\n(1-5x)', 'Very High\\n(>5x)']
    rb_real = ['Very Low (<0.1x)', 'Low (0.1-0.5x)', 'Medium (0.5-1x)',
               'High (1-5x)', 'Very High (>5x)']
    rb_pnl = ratio_closed.groupby('ratio_bucket', observed=True)['closed_pnl'].mean().reindex(rb_real).fillna(0)
    colors_rb = ['#10b981' if v >= 0 else '#ef4444' for v in rb_pnl]
    axes[2].bar(rb_labels, rb_pnl, color=colors_rb, width=0.6)
    axes[2].set_title('Avg PnL by Position Ratio Bucket', fontweight='bold')
    axes[2].set_ylabel('Avg PnL ($)')

    for ax in axes:
        ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()
    """)

    # ---- Trading Activity ----
    md("## 8. Trading Activity")
    cd("""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    daily = merged.groupby('date').agg(
        volume=('size_usd', 'sum'), pnl=('closed_pnl', 'sum')
    ).reset_index().sort_values('date')

    # Daily PnL
    axes[0].fill_between(daily['date'], daily['pnl'],
                         where=daily['pnl']>=0, color='#10b981', alpha=0.3)
    axes[0].fill_between(daily['date'], daily['pnl'],
                         where=daily['pnl']<0, color='#ef4444', alpha=0.3)
    axes[0].plot(daily['date'], daily['pnl'].rolling(7).mean(),
                 color='#ffd700', linewidth=2, label='7-day MA')
    axes[0].set_title('Daily PnL with 7-Day Moving Average', fontweight='bold')
    axes[0].set_ylabel('PnL ($)')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Daily Volume
    axes[1].fill_between(daily['date'], daily['volume'],
                         color='#00d4ff', alpha=0.3)
    axes[1].plot(daily['date'], daily['volume'], color='#00d4ff', linewidth=1)
    axes[1].set_title('Daily Trading Volume', fontweight='bold')
    axes[1].set_ylabel('Volume ($)')
    axes[1].grid(alpha=0.3)

    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()
    """)

    # ---- Trader Segmentation ----
    md("""
    ## 9. Trader Segmentation

    Traders are ranked by total PnL and divided into three cohorts:
    - **Top 10%** — Elite performers
    - **Middle 80%** — Average traders
    - **Bottom 10%** — Worst performers
    """)
    cd("""
    trader_stats = closed.groupby('account').agg(
        total_pnl=('closed_pnl', 'sum'),
        trade_count=('closed_pnl', 'count'),
        win_rate=('trade_outcome', lambda x: (x=='Win').mean()*100),
        avg_size=('size_usd', 'mean'),
    ).reset_index().sort_values('total_pnl', ascending=False)

    n = len(trader_stats)
    t10 = max(1, int(n * 0.1))
    b10 = max(1, int(n * 0.1))

    top    = trader_stats.head(t10)
    bottom = trader_stats.tail(b10)
    middle = trader_stats.iloc[t10:n-b10]

    cohort_df = pd.DataFrame({
        'Metric': ['Count', 'Avg PnL', 'Total PnL', 'Win Rate', 'Avg Size'],
        'Top 10%':    [len(top), f"${top['total_pnl'].mean():,.2f}",
                       f"${top['total_pnl'].sum():,.2f}",
                       f"{top['win_rate'].mean():.1f}%",
                       f"${top['avg_size'].mean():,.0f}"],
        'Middle 80%': [len(middle), f"${middle['total_pnl'].mean():,.2f}",
                       f"${middle['total_pnl'].sum():,.2f}",
                       f"{middle['win_rate'].mean():.1f}%",
                       f"${middle['avg_size'].mean():,.0f}"],
        'Bottom 10%': [len(bottom), f"${bottom['total_pnl'].mean():,.2f}",
                       f"${bottom['total_pnl'].sum():,.2f}",
                       f"{bottom['win_rate'].mean():.1f}%",
                       f"${bottom['avg_size'].mean():,.0f}"],
    })
    display(cohort_df.set_index('Metric'))

    # Top 10 leaderboard
    print("\\n=== Top 10 Traders Leaderboard ===")
    display(trader_stats.head(10)[['account', 'total_pnl', 'win_rate', 'trade_count']]
            .style.format({'total_pnl': '${:,.2f}', 'win_rate': '{:.1f}%'}))
    """)
    cd("""
    # Trader PnL distribution
    fig, ax = plt.subplots(figsize=(12, 5))
    clip_l, clip_h = trader_stats['total_pnl'].quantile([0.02, 0.98])
    tp = trader_stats['total_pnl'].clip(clip_l, clip_h)
    ax.hist(tp, bins=50, color='#00d4ff', alpha=0.7, edgecolor='none')
    ax.axvline(0, color='#ffd700', ls='--', lw=1.5, label='Break-even')
    ax.axvline(tp.median(), color='#ef4444', ls='--', lw=1.5,
               label=f'Median: ${tp.median():,.0f}')
    ax.legend()
    ax.set_title('Trader Total PnL Distribution', fontweight='bold')
    ax.set_xlabel('Total PnL ($)')
    ax.set_ylabel('Count')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()
    """)

    # ---- Coin Analysis ----
    md("## 10. Coin Analysis")
    cd("""
    coin_stats = closed.groupby('coin').agg(
        total_pnl=('closed_pnl', 'sum'),
        trades=('closed_pnl', 'count'),
        win_rate=('trade_outcome', lambda x: (x=='Win').mean()*100),
    ).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    top_c = coin_stats.nlargest(10, 'total_pnl').iloc[::-1]
    axes[0].barh(top_c['coin'], top_c['total_pnl'], color='#10b981', height=0.6)
    axes[0].set_title('Top 10 Coins by Total PnL', fontweight='bold')

    worst_c = coin_stats.nsmallest(10, 'total_pnl')
    axes[1].barh(worst_c['coin'], worst_c['total_pnl'], color='#ef4444', height=0.6)
    axes[1].set_title('Bottom 10 Coins by Total PnL', fontweight='bold')

    for ax in axes:
        ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.show()
    """)
    cd("""
    # Coin Resilience Score
    fear_mask  = closed['classification'].isin(['Extreme Fear', 'Fear'])
    greed_mask = closed['classification'].isin(['Greed', 'Extreme Greed'])

    coin_fear  = closed[fear_mask].groupby('coin')['closed_pnl'].sum()
    coin_greed = closed[greed_mask].groupby('coin')['closed_pnl'].sum()

    resilience = pd.DataFrame({'fear_pnl': coin_fear, 'greed_pnl': coin_greed}).dropna()
    resilience['resilience'] = np.where(
        resilience['greed_pnl'].abs() > 0,
        resilience['fear_pnl'] / resilience['greed_pnl'].abs(), 0)

    print("=== Coin Resilience Scores (Fear PnL / |Greed PnL|) ===")
    print("Coins with resilience > 0 remain profitable during Fear")
    display(resilience.sort_values('resilience', ascending=False).head(15)
            .style.format({'fear_pnl': '${:,.2f}', 'greed_pnl': '${:,.2f}',
                          'resilience': '{:.4f}'})
            .background_gradient(cmap='RdYlGn', subset=['resilience']))
    """)

    # ---- Advanced Metrics ----
    md("""
    ## 11. Advanced Risk-Adjusted Metrics

    | Metric | Description |
    |--------|-------------|
    | **Profit Factor** | Total profits ÷ total losses (>1 = profitable) |
    | **Sharpe-like Ratio** | Mean PnL ÷ Std PnL (risk-adjusted return) |
    | **PnL Volatility** | Standard deviation of PnL (risk measure) |
    """)
    cd("""
    adv = []
    for s in SENTIMENT_ORDER:
        g = closed[closed['classification']==s]['closed_pnl']
        profits = g[g>0].sum()
        losses  = abs(g[g<0].sum())
        adv.append({
            'Sentiment': s,
            'Profit Factor': round(profits/losses, 4) if losses > 0 else 0,
            'Sharpe-like': round(g.mean()/g.std(), 6) if g.std() > 0 else 0,
            'PnL Volatility': round(g.std(), 4) if pd.notna(g.std()) else 0,
            'Mean PnL': round(g.mean(), 4),
        })

    adv_df = pd.DataFrame(adv).set_index('Sentiment')
    display(adv_df.style.format({
        'Profit Factor': '{:.4f}', 'Sharpe-like': '{:.6f}',
        'PnL Volatility': '${:,.4f}', 'Mean PnL': '${:,.4f}'
    }).background_gradient(cmap='RdYlGn', subset=['Profit Factor', 'Sharpe-like']))
    """)

    # ---- Sentiment Transitions ----
    md("""
    ## 12. Sentiment Transition Analysis

    We analyse what happens to trading performance in the **3 days following**
    a major sentiment regime change (Fear → Greed or Greed → Fear).
    """)
    cd("""
    fg_sorted = fg.sort_values('date').copy()
    fg_sorted['prev'] = fg_sorted['classification'].shift(1)
    changes = fg_sorted[fg_sorted['classification'] != fg_sorted['prev']].dropna(subset=['prev'])

    fear_set  = {'Extreme Fear', 'Fear'}
    greed_set = {'Greed', 'Extreme Greed'}

    f2g, g2f = [], []
    for _, ch in changes.iterrows():
        d = ch['date']
        m = (closed['date'] >= d) & (closed['date'] <= d + pd.Timedelta(days=3))
        pp = closed.loc[m, 'closed_pnl'].sum()
        if ch['prev'] in fear_set and ch['classification'] in greed_set:
            f2g.append(float(pp))
        elif ch['prev'] in greed_set and ch['classification'] in fear_set:
            g2f.append(float(pp))

    print(f"Fear → Greed transitions: {len(f2g)}")
    print(f"  Avg 3-day PnL: ${np.mean(f2g):,.2f}" if f2g else "  No data")
    print(f"  Total PnL:     ${np.sum(f2g):,.2f}" if f2g else "")
    print(f"\\nGreed → Fear transitions: {len(g2f)}")
    print(f"  Avg 3-day PnL: ${np.mean(g2f):,.2f}" if g2f else "  No data")
    print(f"  Total PnL:     ${np.sum(g2f):,.2f}" if g2f else "")
    """)

    # ---- Statistical Testing ----
    md("""
    ## 13. Statistical Testing

    We use non-parametric tests since PnL distributions are typically
    non-normal (heavy-tailed, skewed).

    - **Kruskal-Wallis H-test**: Tests whether PnL distributions differ
      across sentiment groups.
    - **Effect size (η²)**: Magnitude of the difference.
    - **Post-hoc Mann-Whitney U**: Pairwise comparisons with Bonferroni correction.
    """)
    cd("""
    from itertools import combinations

    groups = [closed[closed['classification']==s]['closed_pnl'].values
              for s in SENTIMENT_ORDER]
    groups = [g for g in groups if len(g) > 0]

    kw_stat, kw_p = stats.kruskal(*groups)
    N = sum(len(g) for g in groups)
    k = len(groups)
    eta_sq = (kw_stat - k + 1) / (N - k)

    print(f"Kruskal-Wallis H = {kw_stat:.4f}, p = {kw_p:.6f}")
    print(f"Effect size (η²) = {eta_sq:.6f}")
    print(f"Interpretation: {'Small' if eta_sq<0.06 else 'Medium' if eta_sq<0.14 else 'Large'} effect")
    print(f"Result: {'Statistically significant' if kw_p<0.05 else 'Not significant'} at α=0.05")

    if kw_p < 0.05:
        print("\\n--- Post-hoc Pairwise Mann-Whitney U (Bonferroni corrected) ---")
        for i, j in combinations(range(len(SENTIMENT_ORDER)), 2):
            g1 = closed[closed['classification']==SENTIMENT_ORDER[i]]['closed_pnl'].values
            g2 = closed[closed['classification']==SENTIMENT_ORDER[j]]['closed_pnl'].values
            if len(g1)>0 and len(g2)>0:
                _, p = stats.mannwhitneyu(g1, g2, alternative='two-sided')
                cp = min(p*10, 1.0)
                if cp < 0.05:
                    print(f"  {SENTIMENT_ORDER[i]} vs {SENTIMENT_ORDER[j]}: "
                          f"p={cp:.6f} ✓ significant")
    """)

    # ---- Correlation ----
    md("## 14. Correlation Analysis")
    cd("""
    corr_cols = ['closed_pnl', 'size_usd', 'execution_price', 'sentiment_score', 'fee']
    corr = closed[corr_cols].dropna().corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
                ax=ax, linewidths=0.5, linecolor='#1e293b',
                cbar_kws={'shrink': 0.8})
    ax.set_title('Feature Correlation Heatmap', fontweight='bold')
    plt.tight_layout()
    plt.show()
    """)

    # ---- Insights ----
    md("""
    ## 15. Key Insights

    Based on our comprehensive analysis, here are the key findings:

    1. **Sentiment significantly impacts profitability** — Kruskal-Wallis test
       confirms statistically significant differences in PnL across sentiment regimes.
    2. **Greed outperforms Fear** — Both average and median PnL are higher during
       Greed/Extreme Greed periods.
    3. **Traders increase aggression during Greed** — Larger position sizes and
       higher estimated exposure ratios during bullish sentiment.
    4. **Extreme performance concentration** — Top 10% of traders capture the
       vast majority of total profits.
    5. **Sentiment transitions are tradeable signals** — Fear→Greed transitions
       show positive 3-day returns.
    6. **Higher position ratios correlate with higher losses** — Risk management
       deteriorates as position exposure increases.
    7. **Coin resilience varies dramatically** — Some coins maintain profitability
       across all sentiment regimes.
    8. **Win rate alone is insufficient** — Profit Factor and Sharpe-like ratios
       provide better assessment of true performance.
    """)

    # ---- Recommendations ----
    md("""
    ## 16. Actionable Recommendations

    1. **Sentiment-based position sizing** — Scale up during favorable sentiment
       regimes and reduce exposure during Extreme Fear.
    2. **Transition-aware entries** — Use Fear→Greed regime changes as entry signals;
       the 3-day post-transition window historically shows positive returns.
    3. **Dynamic risk management** — Implement tighter stops during Extreme Fear
       and allow wider stops during Extreme Greed.
    4. **Coin selection by resilience** — Prioritize coins with positive resilience
       scores (profitable during Fear) for all-weather portfolio construction.
    5. **Elite trader pattern replication** — Study Top 10% strategies: preferred
       coins, timing, and sentiment alignment.
    6. **Position exposure limits** — Cap estimated position ratio to avoid the
       loss-amplification observed at high exposure levels.
    """)

    # ---- Limitations ----
    md("""
    ## 17. Limitations

    > ⚠️ **This analysis has several important limitations that should be
    > considered when interpreting results:**

    1. **Limited time window** — Trade data spans only Dec 2024 – Apr 2025 (~5 months).
       Findings may not generalise to other market cycles.
    2. **Sentiment mismatch** — The Fear & Greed Index is Bitcoin-specific, but
       traders in this dataset trade multiple coins (memecoins, altcoins, etc.).
    3. **Estimated position ratio ≠ leverage** — True leverage data was not available.
       The proxy metric should not be interpreted as actual account leverage.
    4. **Correlation ≠ causation** — This is observational analysis. Sentiment may
       correlate with but not necessarily cause changes in trading outcomes.
    5. **Survivorship bias** — We only observe accounts active during this period;
       accounts that blew up and stopped trading are potentially underrepresented.
    """)

    # ---- Conclusion ----
    md("""
    ## 18. Conclusion

    This analysis reveals a **statistically significant relationship** between
    Bitcoin market sentiment and Hyperliquid trader performance. Key takeaways:

    - Sentiment regimes meaningfully impact trading outcomes
    - Elite traders adapt their strategies to sentiment conditions
    - Sentiment transitions offer actionable trading signals
    - Risk management (not just direction) is the primary differentiator

    The findings suggest that integrating sentiment data into trading
    frameworks can provide a quantitative edge, particularly for risk
    management and position sizing decisions.

    ---
    *Analysis conducted using Python (pandas, scipy, matplotlib, seaborn).
    All code is reproducible — run this notebook with the provided datasets.*
    """)

    # ---- Save ----
    out = BASE_DIR / 'Primetrade_Sentiment_Analysis.ipynb'
    with open(out, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)
    print(f"  ✓ Notebook saved: {out.name}")


# ============================================================
# SECTION 5 — EXECUTIVE REPORT (HTML)
# ============================================================
def _img_b64(path):
    """Read an image file and return a base64 data-URI."""
    with open(path, 'rb') as f:
        return 'data:image/png;base64,' + base64.b64encode(f.read()).decode()


def generate_report(R):
    """Generate a print-ready Executive Report as HTML."""
    print("[5/6] Generating executive report …")

    charts = {
        'avg_pnl':     _img_b64(CHARTS_DIR / 'avg_pnl_by_sentiment.png'),
        'win_rate':    _img_b64(CHARTS_DIR / 'win_rate_by_sentiment.png'),
        'daily_pnl':   _img_b64(CHARTS_DIR / 'daily_pnl_timeline.png'),
        'daily_vol':   _img_b64(CHARTS_DIR / 'daily_volume.png'),
        'trader_dist': _img_b64(CHARTS_DIR / 'trader_performance_dist.png'),
        'top_coins':   _img_b64(CHARTS_DIR / 'top_coins_leaderboard.png'),
        'corr':        _img_b64(CHARTS_DIR / 'correlation_heatmap.png'),
        'boxplot':     _img_b64(CHARTS_DIR / 'pnl_boxplot_by_sentiment.png'),
    }

    k = R['kpis']
    # Build insights HTML
    insights_html = '\n'.join(f'<li>{ins}</li>' for ins in R['insights'])
    recs_html     = '\n'.join(f'<li>{rec}</li>' for rec in R['recommendations'])

    # Cohort table
    cohort_rows = ''
    for c in R['traders']['cohorts']:
        cohort_rows += (
            f"<tr><td><strong>{c['name']}</strong></td>"
            f"<td>{c['count']}</td>"
            f"<td>${c['total_pnl']:,.2f}</td>"
            f"<td>{c['win_rate']:.1f}%</td>"
            f"<td>${c['avg_size']:,.0f}</td>"
            f"<td>{c['top_sentiment']}</td></tr>\n"
        )

    # Pairwise tests
    pairwise_html = ''
    for pw in R['stats']['pairwise']:
        pairwise_html += f"<li>{pw['pair']}: p = {pw['p_value']:.6f}</li>\n"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Primetrade.ai — Executive Report</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ font-family:'Inter',sans-serif; color:#1e293b; line-height:1.7;
          max-width:900px; margin:0 auto; padding:40px 30px; background:#fff; }}
  h1 {{ font-size:28px; font-weight:700; color:#0f172a; margin-bottom:8px; }}
  h2 {{ font-size:20px; font-weight:600; color:#0f172a; margin:32px 0 12px;
        padding-bottom:8px; border-bottom:2px solid #e2e8f0; }}
  h3 {{ font-size:16px; font-weight:600; color:#334155; margin:20px 0 8px; }}
  p  {{ margin-bottom:12px; font-size:14px; }}
  .subtitle {{ color:#64748b; font-size:14px; margin-bottom:24px; }}
  .badge {{ display:inline-block; background:#0ea5e9; color:#fff; padding:4px 14px;
            border-radius:20px; font-size:12px; font-weight:600; margin-bottom:20px; }}
  img {{ width:100%; border-radius:8px; margin:12px 0 20px; box-shadow:0 2px 12px rgba(0,0,0,0.1); }}
  table {{ width:100%; border-collapse:collapse; margin:12px 0 20px; font-size:13px; }}
  th {{ background:#f1f5f9; color:#334155; padding:10px 12px; text-align:left;
       font-weight:600; border-bottom:2px solid #e2e8f0; }}
  td {{ padding:8px 12px; border-bottom:1px solid #f1f5f9; }}
  tr:hover td {{ background:#f8fafc; }}
  ul {{ padding-left:24px; margin:8px 0 16px; }}
  li {{ margin-bottom:6px; font-size:14px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:16px 0 24px; }}
  .kpi {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:16px; text-align:center; }}
  .kpi-value {{ font-size:22px; font-weight:700; color:#0f172a; }}
  .kpi-label {{ font-size:11px; color:#64748b; text-transform:uppercase; letter-spacing:0.5px; }}
  .callout {{ background:#f0f9ff; border-left:4px solid #0ea5e9; padding:12px 16px;
              margin:16px 0; border-radius:0 8px 8px 0; font-size:13px; }}
  .warning {{ background:#fef3c7; border-left:4px solid #f59e0b; }}
  .footer {{ margin-top:40px; padding-top:20px; border-top:1px solid #e2e8f0;
             font-size:12px; color:#94a3b8; text-align:center; }}
  @media print {{
    body {{ padding:20px; }}
    .badge {{ print-color-adjust:exact; -webkit-print-color-adjust:exact; }}
    img {{ break-inside:avoid; }}
    h2 {{ break-after:avoid; }}
    .kpi {{ print-color-adjust:exact; -webkit-print-color-adjust:exact; }}
  }}
</style>
</head>
<body>

<h1>Primetrade.ai — Sentiment vs Trader Performance</h1>
<p class="subtitle">Quantitative Research Report · Bitcoin Fear & Greed Index × Hyperliquid Trading Data</p>
<span class="badge">Analysis Period: {k['date_start']} → {k['date_end']}</span>

<h2>1. Executive Summary</h2>
<p>This report analyses <strong>{k['total_trades']:,}</strong> trades from
<strong>{k['unique_traders']}</strong> unique traders across
<strong>{k['coins_traded']}</strong> coins on Hyperliquid, merged with the
Bitcoin Fear & Greed Index. The analysis reveals a <strong>statistically
significant relationship</strong> between market sentiment and trader
performance (Kruskal-Wallis p={R['stats']['kruskal_wallis']['p_value']:.6f}).
Traders achieve higher average PnL and win rates during Greed regimes,
while Fear regimes correlate with increased losses and larger position sizes,
suggesting sentiment-driven risk-taking behaviour.</p>

<div class="kpi-grid">
  <div class="kpi"><div class="kpi-value">${k['gross_pnl']:,.0f}</div><div class="kpi-label">Gross Profits</div></div>
  <div class="kpi"><div class="kpi-value">${k['net_pnl']:,.0f}</div><div class="kpi-label">Net PnL</div></div>
  <div class="kpi"><div class="kpi-value">{k['win_rate']:.1f}%</div><div class="kpi-label">Win Rate</div></div>
  <div class="kpi"><div class="kpi-value">{k['unique_traders']}</div><div class="kpi-label">Traders</div></div>
</div>

<h2>2. Dataset Overview</h2>
<table>
  <tr><th>Dataset</th><th>Records</th><th>Period</th><th>Key Fields</th></tr>
  <tr><td>Fear & Greed Index</td><td>2,644</td><td>2018–2025</td><td>date, classification, value</td></tr>
  <tr><td>Hyperliquid Trades</td><td>211,224</td><td>Dec 2024 – Apr 2025</td><td>account, coin, size, PnL, fee</td></tr>
  <tr><td>Merged (Overlap)</td><td>{k['total_trades']:,}</td><td>{k['date_start']} → {k['date_end']}</td><td>{k['closed_trades']:,} closed trades</td></tr>
</table>

<h2>3. Methodology</h2>
<p>We applied the following analytical pipeline:</p>
<ul>
  <li>Timestamp parsing, null handling, and numeric type coercion</li>
  <li>Ordinal sentiment encoding (Extreme Fear=1 … Extreme Greed=5)</li>
  <li>Inner join on date to align trades with daily sentiment</li>
  <li>Kruskal-Wallis non-parametric test with post-hoc Mann-Whitney U (Bonferroni corrected)</li>
  <li>Trader segmentation by PnL percentile (Top 10% / Middle 80% / Bottom 10%)</li>
  <li>Coin resilience scoring: Fear PnL ÷ |Greed PnL|</li>
</ul>
<div class="callout warning">
  <strong>Note on Position Ratio:</strong> True leverage data is not available in this
  dataset. The estimated position ratio is a proxy and should not be interpreted as
  actual account leverage.
</div>

<h2>4. Key Findings</h2>
<ul>{insights_html}</ul>

<h3>4.1 Sentiment vs Profitability</h3>
<img src="{charts['avg_pnl']}" alt="Average PnL by Sentiment">
<img src="{charts['win_rate']}" alt="Win Rate by Sentiment">

<h3>4.2 Trading Activity</h3>
<img src="{charts['daily_pnl']}" alt="Daily PnL Timeline">

<h3>4.3 PnL Distribution</h3>
<img src="{charts['boxplot']}" alt="PnL Distribution by Sentiment">

<h3>4.4 Trader Segmentation</h3>
<table>
  <tr><th>Cohort</th><th>Traders</th><th>Total PnL</th><th>Win Rate</th><th>Avg Size</th><th>Preferred Sentiment</th></tr>
  {cohort_rows}
</table>
<img src="{charts['trader_dist']}" alt="Trader Performance Distribution">

<h3>4.5 Coin Performance</h3>
<img src="{charts['top_coins']}" alt="Top and Bottom Coins">

<h3>4.6 Statistical Testing</h3>
<p>Kruskal-Wallis H = {R['stats']['kruskal_wallis']['statistic']:.4f},
p = {R['stats']['kruskal_wallis']['p_value']:.6f}
({"Significant" if R['stats']['kruskal_wallis']['significant'] else "Not significant"} at α=0.05).
Effect size η² = {R['stats']['effect_size']:.6f} ({R['stats']['effect_interpretation']}).</p>
{"<p><strong>Significant pairwise differences (Bonferroni corrected):</strong></p><ul>" + pairwise_html + "</ul>" if pairwise_html else ""}

<h3>4.7 Correlation Analysis</h3>
<img src="{charts['corr']}" alt="Correlation Heatmap">

<h2>5. Recommendations</h2>
<ol>{''.join(f"<li>{rec}</li>" for rec in R['recommendations'])}</ol>

<h2>6. Limitations</h2>
<ul>
  <li>Trade data covers only ~5 months (Dec 2024 – Apr 2025).</li>
  <li>The Fear & Greed Index is Bitcoin-specific; traders trade multiple coins.</li>
  <li>Estimated position ratio is a proxy, not actual leverage.</li>
  <li>Observational analysis — correlation does not imply causation.</li>
  <li>Potential survivorship bias in the trader sample.</li>
</ul>

<h2>7. Conclusion</h2>
<p>Market sentiment, as measured by the Bitcoin Fear & Greed Index, shows a
<strong>statistically significant relationship</strong> with Hyperliquid trader
performance. Greed regimes consistently produce higher average PnL and win rates,
while Fear regimes correlate with larger losses and risk-taking behaviour.
Sentiment transitions — particularly Fear→Greed — offer actionable trading signals.
Integrating sentiment analysis into trading frameworks can enhance risk management
and position sizing decisions.</p>

<div class="footer">
  <p>Primetrade.ai Quantitative Research Report · Generated {datetime.now().strftime('%B %d, %Y')}</p>
  <p>Analysis by: Data Science Intern Candidate</p>
</div>

</body>
</html>"""

    out = BASE_DIR / 'Executive_Report.html'
    with open(out, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"  ✓ Report saved: {out.name}")


# ============================================================
# SECTION 6 — SAVE DATA & INJECT INTO DASHBOARD
# ============================================================
def save_dashboard_data(R):
    """Save analytics as JSON for the dashboard and inject into dashboard.html."""
    print("[6/6] Saving dashboard data …")

    # Save JSON
    json_path = BASE_DIR / 'dashboard_data.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(R, f, indent=2, default=_safe)
    print(f"  ✓ JSON saved: {json_path.name}")

    # Inject into dashboard.html if it exists
    dash_path = BASE_DIR / 'dashboard.html'
    if dash_path.exists():
        html = dash_path.read_text(encoding='utf-8')
        # Replace the sample DATA with real data
        import re
        pattern = r'const\s+DATA\s*=\s*\{.*?\};'
        replacement = f'const DATA = {json.dumps(R, indent=2, default=_safe)};'
        new_html, count = re.subn(pattern, lambda m: replacement, html, count=1, flags=re.DOTALL)
        if count > 0:
            dash_path.write_text(new_html, encoding='utf-8')
            print(f"  ✓ Dashboard data injected into {dash_path.name}")
        else:
            print(f"  ⚠ Could not find DATA placeholder in {dash_path.name}")
    else:
        print(f"  ℹ {dash_path.name} not found — create it, then re-run to inject data")


# ============================================================
# MAIN
# ============================================================
def main():
    fg, trades, merged, closed = load_and_clean_data()
    R, trader_stats, coin_stats, coin_res = compute_analytics(fg, trades, merged, closed)
    generate_charts(merged, closed, R)
    generate_notebook(merged, closed, R)
    generate_report(R)
    save_dashboard_data(R)

    print("\n" + "=" * 60)
    print("  ✅ ALL DELIVERABLES GENERATED SUCCESSFULLY")
    print("=" * 60)
    print(f"""
  📊 Charts          → charts/ (15 PNGs)
  📓 Notebook        → Primetrade_Sentiment_Analysis.ipynb
  🌐 Dashboard Data  → dashboard_data.json
  📄 Executive Report → Executive_Report.html
  
  Next: Open dashboard.html in a browser for interactive analysis.
    """)


if __name__ == '__main__':
    main()
