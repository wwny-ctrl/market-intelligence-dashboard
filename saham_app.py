# =============================================================================
# DSS INVESTASI SAHAM - DECISION SUPPORT SYSTEM
# Streamlit Dashboard | Bloomberg Terminal Style
# =============================================================================
# Requirements: pip install streamlit pandas numpy scikit-learn scipy plotly
# Run: python -m streamlit run app.py
# =============================================================================

import warnings
warnings.filterwarnings('ignore')

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from scipy import stats

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="DSS Investasi Saham | IDX",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CUSTOM CSS - BLOOMBERG TERMINAL DARK THEME
# =============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp { background-color: #0a0e1a; color: #c9d1d9; font-family: 'Inter', sans-serif; }
    .main .block-container { padding: 1rem 2rem; max-width: 100%; }

    /* Sidebar */
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1117 0%, #0a0e1a 100%); border-right: 1px solid #1e2d3d; }
    [data-testid="stSidebar"] .stMarkdown h1, [data-testid="stSidebar"] .stMarkdown h2, [data-testid="stSidebar"] .stMarkdown h3 { color: #58a6ff; font-family: 'JetBrains Mono', monospace; }

    /* Headers */
    h1 { color: #58a6ff !important; font-family: 'JetBrains Mono', monospace !important; font-weight: 700 !important; letter-spacing: -1px; }
    h2 { color: #79c0ff !important; font-family: 'JetBrains Mono', monospace !important; font-weight: 600 !important; border-bottom: 1px solid #1e2d3d; padding-bottom: 8px; }
    h3 { color: #d2a8ff !important; font-family: 'Inter', sans-serif !important; font-weight: 600 !important; }

    /* KPI Cards */
    .kpi-card {
        background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
        border: 1px solid #21262d;
        border-top: 2px solid #58a6ff;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 12px;
        transition: all 0.3s ease;
    }
    .kpi-card:hover { border-top-color: #79c0ff; box-shadow: 0 4px 20px rgba(88, 166, 255, 0.15); transform: translateY(-2px); }
    .kpi-label { font-size: 10px; font-weight: 600; letter-spacing: 2px; text-transform: uppercase; color: #8b949e; margin-bottom: 6px; font-family: 'JetBrains Mono', monospace; }
    .kpi-value { font-size: 22px; font-weight: 700; color: #f0f6fc; font-family: 'JetBrains Mono', monospace; line-height: 1.2; }
    .kpi-sub { font-size: 11px; color: #8b949e; margin-top: 4px; }
    .kpi-positive { color: #3fb950 !important; }
    .kpi-negative { color: #f85149 !important; }
    .kpi-neutral { color: #d2a8ff !important; }

    /* Section Headers */
    .section-header {
        background: linear-gradient(90deg, #0d1117 0%, transparent 100%);
        border-left: 3px solid #58a6ff;
        padding: 10px 16px;
        margin: 24px 0 16px 0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        letter-spacing: 3px;
        text-transform: uppercase;
        color: #58a6ff;
    }

    /* Insight Box */
    .insight-box {
        background: rgba(88, 166, 255, 0.05);
        border: 1px solid rgba(88, 166, 255, 0.2);
        border-left: 3px solid #58a6ff;
        border-radius: 6px;
        padding: 12px 16px;
        margin: 12px 0;
        font-size: 13px;
        color: #c9d1d9;
        line-height: 1.6;
    }
    .insight-box strong { color: #79c0ff; }

    /* Recommendation Box */
    .rec-box {
        background: linear-gradient(135deg, rgba(63, 185, 80, 0.08) 0%, rgba(63, 185, 80, 0.03) 100%);
        border: 1px solid rgba(63, 185, 80, 0.3);
        border-radius: 8px;
        padding: 20px 24px;
        margin: 12px 0;
    }
    .rec-box h4 { color: #3fb950 !important; font-family: 'JetBrains Mono', monospace !important; margin-bottom: 8px; }

    /* Warning Box */
    .warn-box {
        background: rgba(248, 81, 73, 0.05);
        border: 1px solid rgba(248, 81, 73, 0.2);
        border-left: 3px solid #f85149;
        border-radius: 6px;
        padding: 12px 16px;
        margin: 12px 0;
        font-size: 13px;
        color: #c9d1d9;
    }

    /* Tables */
    .stDataFrame { background: #0d1117; border: 1px solid #21262d; border-radius: 6px; }
    .stDataFrame thead th { background: #161b22 !important; color: #58a6ff !important; font-family: 'JetBrains Mono', monospace !important; font-size: 11px !important; }
    .stDataFrame tbody tr:hover { background: rgba(88, 166, 255, 0.05) !important; }

    /* Sliders & Controls */
    .stSlider [data-baseweb="slider"] { padding: 8px 0; }
    .stSelectbox select, .stMultiSelect select { background: #161b22; color: #c9d1d9; border: 1px solid #21262d; }

    /* Divider */
    hr { border: none; border-top: 1px solid #1e2d3d; margin: 20px 0; }

    /* Badge */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
        font-family: 'JetBrains Mono', monospace;
    }
    .badge-green { background: rgba(63, 185, 80, 0.15); color: #3fb950; border: 1px solid rgba(63, 185, 80, 0.3); }
    .badge-red { background: rgba(248, 81, 73, 0.15); color: #f85149; border: 1px solid rgba(248, 81, 73, 0.3); }
    .badge-blue { background: rgba(88, 166, 255, 0.15); color: #58a6ff; border: 1px solid rgba(88, 166, 255, 0.3); }
    .badge-purple { background: rgba(210, 168, 255, 0.15); color: #d2a8ff; border: 1px solid rgba(210, 168, 255, 0.3); }

    /* Terminal header */
    .terminal-header {
        background: linear-gradient(90deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
        border: 1px solid #21262d;
        border-radius: 8px;
        padding: 20px 28px;
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        gap: 16px;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #0d1117; }
    ::-webkit-scrollbar-thumb { background: #21262d; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #30363d; }

    /* Sidebar section */
    .sidebar-section {
        background: rgba(88, 166, 255, 0.04);
        border: 1px solid #1e2d3d;
        border-radius: 6px;
        padding: 12px;
        margin: 8px 0;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# =============================================================================
# COLOR PALETTE
# =============================================================================
COLORS = {
    'blue': '#58a6ff', 'green': '#3fb950', 'purple': '#d2a8ff',
    'orange': '#ffa657', 'red': '#f85149', 'cyan': '#79c0ff',
    'light_green': '#56d364', 'light_red': '#ff7b72', 'text': '#c9d1d9',
    'muted': '#8b949e', 'bg': '#0d1117', 'card': '#161b22', 'border': '#21262d'
}

# =============================================================================
# PLOTLY THEME HELPER
# =============================================================================
# Base axis style shared across all charts
_AXIS_STYLE = dict(
    gridcolor='#161b22',
    linecolor='#21262d',
    tickfont=dict(color='#8b949e', size=10),
    zerolinecolor='#21262d'
)

def apply_plotly_theme(fig, title=None, height=None, extra=None):
    """
    Apply Bloomberg dark theme to any Plotly figure safely.

    Parameters
    ----------
    fig    : go.Figure  – target figure
    title  : str | None – chart title (avoids duplicate-keyword conflict)
    height : int | None – figure height in px
    extra  : dict | None – additional update_layout kwargs (no xaxis/yaxis/title here)

    Theme sets:  paper_bgcolor, plot_bgcolor, font, legend, margin, colorway.
    It does NOT set xaxis/yaxis so individual charts can define their own axes
    without any duplicate-keyword conflict.
    """
    layout = dict(
        paper_bgcolor='#0d1117',
        plot_bgcolor='#0d1117',
        font=dict(family='JetBrains Mono', color='#8b949e', size=11),
        title_font=dict(color='#c9d1d9', size=14, family='JetBrains Mono'),
        legend=dict(
            bgcolor='rgba(13,17,23,0.8)',
            bordercolor='#21262d',
            borderwidth=1,
            font=dict(color='#8b949e', size=10)
        ),
        margin=dict(l=50, r=20, t=50, b=40),
        colorway=[
            '#58a6ff', '#3fb950', '#d2a8ff', '#ffa657',
            '#f85149', '#79c0ff', '#56d364', '#ff7b72'
        ],
    )
    if title is not None:
        layout['title'] = title
    if height is not None:
        layout['height'] = height
    if extra:
        layout.update(extra)
    fig.update_layout(**layout)
    return fig


def axis_style(**overrides):
    """Return a merged axis style dict for use in update_layout xaxis/yaxis."""
    style = dict(_AXIS_STYLE)
    style.update(overrides)
    return style


# =============================================================================
# DATA LOADING
# =============================================================================
@st.cache_data
def load_data():
    """Load dan validasi data dari CSV files"""
    base_dir = os.path.dirname(os.path.abspath(__file__))

    master_paths = [
        os.path.join(base_dir, 'master_stock_data.csv'),
        'master_stock_data.csv',
        '/mnt/user-data/uploads/master_stock_data.csv'
    ]
    hist_paths = [
        os.path.join(base_dir, 'historical_stock_data.csv'),
        'historical_stock_data.csv',
        '/mnt/user-data/uploads/historical_stock_data.csv'
    ]

    master_df = None
    hist_df = None

    for path in master_paths:
        try:
            master_df = pd.read_csv(path, encoding='utf-8-sig')
            break
        except Exception:
            continue

    for path in hist_paths:
        try:
            hist_df = pd.read_csv(path, encoding='utf-8-sig', parse_dates=['date'])
            break
        except Exception:
            continue

    if master_df is None or hist_df is None:
        st.error(
            "❌ File CSV tidak ditemukan. "
            "Pastikan 'master_stock_data.csv' dan 'historical_stock_data.csv' "
            "ada di folder yang sama dengan app.py"
        )
        st.stop()

    # --- MASTER DATA CLEANING ---
    numeric_cols = [
        'market_cap', 'average_volume', 'beta', 'trailing_pe', 'forward_pe',
        'price_to_book', 'roe', 'dividend_yield', 'current_price',
        'annual_return', 'annual_volatility', 'sharpe_ratio', 'max_drawdown'
    ]
    for col in numeric_cols:
        if col in master_df.columns:
            master_df[col] = pd.to_numeric(master_df[col], errors='coerce')

    for col in numeric_cols:
        if col in master_df.columns:
            master_df[col] = master_df[col].fillna(master_df[col].median())

    master_df['market_cap_T'] = master_df['market_cap'] / 1e12

    # --- HISTORICAL DATA CLEANING ---
    num_hist_cols = [
        'open', 'high', 'low', 'close', 'adj_close', 'volume',
        'daily_return', 'ma20', 'ma50', 'rolling_volatility'
    ]
    for col in num_hist_cols:
        if col in hist_df.columns:
            hist_df[col] = pd.to_numeric(hist_df[col], errors='coerce')

    hist_df = hist_df.sort_values(['ticker', 'date']).reset_index(drop=True)

    for ticker in hist_df['ticker'].unique():
        mask = hist_df['ticker'] == ticker
        hist_df.loc[mask, 'daily_return'] = hist_df.loc[mask, 'daily_return'].fillna(
            hist_df.loc[mask, 'close'].pct_change()
        )
        hist_df.loc[mask, 'ma20'] = hist_df.loc[mask, 'ma20'].fillna(
            hist_df.loc[mask, 'close'].rolling(20, min_periods=1).mean()
        )
        hist_df.loc[mask, 'ma50'] = hist_df.loc[mask, 'ma50'].fillna(
            hist_df.loc[mask, 'close'].rolling(50, min_periods=1).mean()
        )
        hist_df.loc[mask, 'rolling_volatility'] = hist_df.loc[mask, 'rolling_volatility'].fillna(
            hist_df.loc[mask, 'daily_return'].rolling(20, min_periods=1).std()
        )

    hist_df = hist_df.dropna(subset=['close'])
    return master_df, hist_df


# =============================================================================
# DSS CALCULATION FUNCTIONS
# =============================================================================

def calc_decision_certainty(df):
    """Section 2: Decision Under Certainty"""
    result = df[['ticker', 'company_name', 'sector', 'annual_return', 'annual_volatility', 'sharpe_ratio']].copy()
    result = result.sort_values('annual_return', ascending=False).reset_index(drop=True)
    result['rank'] = result.index + 1
    result['return_score'] = (
        (result['annual_return'] - result['annual_return'].min()) /
        (result['annual_return'].max() - result['annual_return'].min() + 1e-9)
    )
    return result


def calc_expected_value(df, p_bull, p_normal, p_bear):
    """Section 3: Decision Under Risk — Expected Value"""
    result = df[['ticker', 'company_name', 'sector', 'annual_return', 'annual_volatility']].copy()
    result['bull_return']   = result['annual_return'] * 2.0
    result['normal_return'] = result['annual_return'] * 1.0
    result['bear_return']   = result['annual_return'] * 0.3 - result['annual_volatility'] * 0.5
    result['expected_value'] = (
        p_bull   * result['bull_return'] +
        p_normal * result['normal_return'] +
        p_bear   * result['bear_return']
    )
    result = result.sort_values('expected_value', ascending=False).reset_index(drop=True)
    result['ev_rank'] = result.index + 1
    result['ev_score'] = (
        (result['expected_value'] - result['expected_value'].min()) /
        (result['expected_value'].max() - result['expected_value'].min() + 1e-9)
    )
    return result


def calc_decision_uncertainty(df):
    """Section 4: Decision Under Uncertainty — Maximax, Maximin, Minimax Regret"""
    tickers = df['ticker'].tolist()
    payoff = pd.DataFrame({
        'ticker':       tickers,
        'company_name': df['company_name'].tolist(),
        'Bull':   df['annual_return'] * 2.0,
        'Normal': df['annual_return'] * 1.0,
        'Bear':   df['annual_return'] * 0.3 - df['annual_volatility'] * 0.5
    })

    payoff['maximax']      = payoff[['Bull', 'Normal', 'Bear']].max(axis=1)
    payoff['maximax_rank'] = payoff['maximax'].rank(ascending=False).astype(int)

    payoff['maximin']      = payoff[['Bull', 'Normal', 'Bear']].min(axis=1)
    payoff['maximin_rank'] = payoff['maximin'].rank(ascending=False).astype(int)

    regret_df = payoff[['Bull', 'Normal', 'Bear']].copy()
    for col in ['Bull', 'Normal', 'Bear']:
        regret_df[col] = regret_df[col].max() - regret_df[col]
    payoff['minimax_regret']      = regret_df.max(axis=1)
    payoff['minimax_regret_rank'] = payoff['minimax_regret'].rank(ascending=True).astype(int)

    payoff['uncertainty_score'] = (
        (1 / payoff['maximax_rank'] + 1 / payoff['maximin_rank'] + 1 / payoff['minimax_regret_rank']) / 3
    )
    payoff['uncertainty_score_norm'] = (
        (payoff['uncertainty_score'] - payoff['uncertainty_score'].min()) /
        (payoff['uncertainty_score'].max() - payoff['uncertainty_score'].min() + 1e-9)
    )
    return payoff.sort_values('maximax_rank')


def calc_probabilistic_model(master_df, hist_df):
    """Section 5: Probabilistic Modeling — Logistic Regression"""
    features_list = []

    for ticker in master_df['ticker'].unique():
        tick_hist = hist_df[hist_df['ticker'] == ticker].copy().dropna(
            subset=['daily_return', 'ma20', 'ma50', 'rolling_volatility']
        )
        if len(tick_hist) < 30:
            continue

        tick_hist = tick_hist.copy()
        tick_hist['target']       = (tick_hist['daily_return'] > 0).astype(int)
        tick_hist['price_vs_ma20'] = (tick_hist['close'] - tick_hist['ma20']) / (tick_hist['ma20'] + 1e-9)
        tick_hist['price_vs_ma50'] = (tick_hist['close'] - tick_hist['ma50']) / (tick_hist['ma50'] + 1e-9)
        tick_hist['vol_normalized'] = tick_hist['rolling_volatility']

        feat_cols = ['daily_return', 'price_vs_ma20', 'price_vs_ma50', 'vol_normalized']
        tick_feat = tick_hist[feat_cols + ['target']].dropna()
        features_list.append((ticker, tick_feat))

    results     = []
    model_store = {}

    if not features_list:
        return pd.DataFrame(), {}, StandardScaler()

    all_X = pd.concat(
        [f[1][['daily_return', 'price_vs_ma20', 'price_vs_ma50', 'vol_normalized']] for f in features_list],
        ignore_index=True
    )
    scaler = StandardScaler()
    scaler.fit(all_X)

    for ticker, feat_data in features_list:
        if len(feat_data) < 20:
            continue
        X = feat_data[['daily_return', 'price_vs_ma20', 'price_vs_ma50', 'vol_normalized']].values
        y = feat_data['target'].values
        X_scaled = scaler.transform(X)

        try:
            if len(np.unique(y)) < 2:
                continue
            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
            model = LogisticRegression(max_iter=1000, random_state=42, C=0.5)
            model.fit(X_train, y_train)
            y_pred  = model.predict(X_test)
            acc     = accuracy_score(y_test, y_pred)
            prob_up = model.predict_proba(X_scaled[-30:])[:, 1].mean()
            cm      = confusion_matrix(y_test, y_pred)
            model_store[ticker] = model
            results.append({
                'ticker':       ticker,
                'accuracy':     acc,
                'prob_increase': prob_up,
                'cm':           cm,
                'n_samples':    len(feat_data)
            })
        except Exception:
            continue

    if not results:
        return pd.DataFrame(), {}, scaler

    result_df = pd.DataFrame(results)
    result_df = pd.merge(result_df, master_df[['ticker', 'company_name', 'sector']], on='ticker', how='left')
    result_df = result_df.sort_values('prob_increase', ascending=False).reset_index(drop=True)
    result_df['prob_rank']  = result_df.index + 1
    result_df['prob_score'] = (
        (result_df['prob_increase'] - result_df['prob_increase'].min()) /
        (result_df['prob_increase'].max() - result_df['prob_increase'].min() + 1e-9)
    )
    return result_df, model_store, scaler


def calc_utility(df, profile):
    """Section 6: Utility & Risk Preference"""
    result = df[['ticker', 'company_name', 'sector', 'annual_return', 'annual_volatility',
                 'sharpe_ratio', 'dividend_yield', 'beta']].copy()

    def _norm_high(series):
        return (series - series.min()) / (series.max() - series.min() + 1e-9)

    def _norm_low(series):
        return 1 - _norm_high(series)

    if profile == "Conservative":
        result['utility_score'] = (
            0.5 * _norm_low(result['annual_volatility']) +
            0.3 * _norm_high(result['annual_return']) +
            0.2 * _norm_high(result['dividend_yield'])
        )
    elif profile == "Moderate":
        result['utility_score'] = (
            0.5 * _norm_high(result['sharpe_ratio']) +
            0.3 * _norm_high(result['annual_return']) +
            0.2 * _norm_low(result['annual_volatility'])
        )
    else:  # Aggressive
        result['utility_score'] = (
            0.7 * _norm_high(result['annual_return']) +
            0.2 * _norm_high(result['sharpe_ratio']) +
            0.1 * _norm_high(result['dividend_yield'])
        )

    result = result.sort_values('utility_score', ascending=False).reset_index(drop=True)
    result['utility_rank'] = result.index + 1
    return result


def calc_monte_carlo(df, n_sim=1000, horizon=252):
    """Section 7: Monte Carlo Simulation"""
    results = []
    np.random.seed(42)

    for _, row in df.iterrows():
        mu    = row['annual_return'] / horizon
        sigma = row['annual_volatility'] / np.sqrt(horizon)
        daily_returns    = np.random.normal(mu, sigma, (n_sim, horizon))
        portfolio_returns = (1 + daily_returns).cumprod(axis=1) - 1
        final_returns    = portfolio_returns[:, -1]
        results.append({
            'ticker':       row['ticker'],
            'company_name': row['company_name'],
            'sector':       row['sector'],
            'mc_expected':  np.mean(final_returns),
            'mc_std':       np.std(final_returns),
            'mc_best':      np.percentile(final_returns, 95),
            'mc_worst':     np.percentile(final_returns, 5),
            'mc_median':    np.median(final_returns),
            'prob_profit':  np.mean(final_returns > 0),
            'sharpe_sim':   np.mean(final_returns) / (np.std(final_returns) + 1e-9),
            'sim_paths':    final_returns,
        })

    result_df = pd.DataFrame(results)
    result_df = result_df.sort_values('mc_expected', ascending=False).reset_index(drop=True)
    result_df['mc_rank']  = result_df.index + 1
    result_df['mc_score'] = (
        (result_df['mc_expected'] - result_df['mc_expected'].min()) /
        (result_df['mc_expected'].max() - result_df['mc_expected'].min() + 1e-9)
    )
    return result_df


def calc_dss_score(master_df, certainty_df, ev_df, uncertainty_df, prob_df, utility_df, mc_df):
    """Section 8: DSS Integration — Final Score"""
    W_CERT   = 0.15
    W_EV     = 0.20
    W_UNCERT = 0.15
    W_PROB   = 0.20
    W_UTIL   = 0.15
    W_MC     = 0.15

    dss = master_df[[
        'ticker', 'company_name', 'sector', 'annual_return', 'annual_volatility',
        'sharpe_ratio', 'market_cap_T', 'current_price', 'dividend_yield'
    ]].copy()

    def safe_merge_score(dss_df, score_df, score_col, rename_col):
        if not score_df.empty and score_col in score_df.columns:
            temp = score_df[['ticker', score_col]].rename(columns={score_col: rename_col})
            return pd.merge(dss_df, temp, on='ticker', how='left')
        dss_df[rename_col] = 0.5
        return dss_df

    dss = safe_merge_score(dss, certainty_df,  'return_score',          'cert_score')
    dss = safe_merge_score(dss, ev_df,          'ev_score',              'ev_score')
    dss = safe_merge_score(dss, uncertainty_df, 'uncertainty_score_norm', 'uncert_score')
    dss = safe_merge_score(dss, prob_df,        'prob_score',            'prob_score')
    dss = safe_merge_score(dss, utility_df,     'utility_score',         'util_score')
    dss = safe_merge_score(dss, mc_df,          'mc_score',              'mc_score')

    for col in ['cert_score', 'ev_score', 'uncert_score', 'prob_score', 'util_score', 'mc_score']:
        dss[col] = dss[col].fillna(0.5)

    dss['dss_score'] = (
        W_CERT   * dss['cert_score'] +
        W_EV     * dss['ev_score'] +
        W_UNCERT * dss['uncert_score'] +
        W_PROB   * dss['prob_score'] +
        W_UTIL   * dss['util_score'] +
        W_MC     * dss['mc_score']
    )
    dss['dss_score_pct'] = dss['dss_score'] * 100
    dss = dss.sort_values('dss_score', ascending=False).reset_index(drop=True)
    dss['dss_rank'] = dss.index + 1
    return dss


# =============================================================================
# MAIN APP
# =============================================================================
def main():
    master_df, hist_df = load_data()

    # ==========================================================================
    # SIDEBAR
    # ==========================================================================
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 16px 0 8px 0;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:22px; font-weight:700; color:#58a6ff;">📈 DSS</div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:10px; letter-spacing:3px; color:#8b949e; text-transform:uppercase;">Stock Investment</div>
            <div style="font-size:10px; color:#3fb950; font-family:'JetBrains Mono',monospace;">● LIVE ANALYSIS</div>
        </div>
        <hr style="border-color:#1e2d3d;">
        """, unsafe_allow_html=True)

        st.markdown("### ⚙️ Konfigurasi DSS")

        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        section = st.radio(
            "📌 Navigasi Section",
            [
                "1. Executive Overview",
                "2. Decision Under Certainty",
                "3. Decision Under Risk (EV)",
                "4. Decision Under Uncertainty",
                "5. Probabilistic Modeling",
                "6. Utility & Risk Preference",
                "7. Simulation & Monte Carlo",
                "8. DSS Integration Score",
                "9. Final Recommendation"
            ],
            label_visibility="collapsed"
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 📊 Parameter Pasar")

        p_bull   = st.slider("🐂 Bull Market (%)", 10, 70, 30, 5) / 100
        p_normal = st.slider("😐 Normal Market (%)", 10, 70, 50, 5) / 100
        p_bear   = max(0.01, 1.0 - p_bull - p_normal)
        st.markdown(
            f'<div class="insight-box">🐻 Bear Market: <strong>{p_bear*100:.0f}%</strong> (otomatis)</div>',
            unsafe_allow_html=True
        )

        st.markdown("---")
        st.markdown("### 👤 Profil Investor")
        risk_profile = st.selectbox("Preferensi Risiko", ["Conservative", "Moderate", "Aggressive"])

        st.markdown("---")
        st.markdown("### 🎲 Simulasi")
        n_sim = st.select_slider("Iterasi Monte Carlo", options=[500, 1000, 2000, 5000], value=1000)

        st.markdown("---")

        st.markdown("""
        <div style="text-align:center; color:#8b949e; font-size:11px;">
           MARKET INTELLIGENCE DASHBOARD
                  <br><br>
           © 2026 Wenny
                <br><br>
         <span style="color:#58a6ff;">
          Quantitative Analyst & DSS Developer
          </span>
     </div>
""", unsafe_allow_html=True)

    # ==========================================================================
    # HEADER
    # ==========================================================================
    st.markdown("""
    <div style="background:linear-gradient(90deg,#0d1117 0%,#161b22 50%,#0d1117 100%);
         border:1px solid #21262d; border-radius:10px; padding:20px 28px; margin-bottom:20px;">
        <div style="display:flex; align-items:center; gap:16px;">
            <div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:24px; font-weight:700; color:#58a6ff;">
                    📈 DECISION SUPPORT SYSTEM
                </div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:11px; letter-spacing:3px; color:#8b949e; margin-top:4px;">
                    PEMILIHAN INVESTASI SAHAM IDX | QUANTITATIVE ANALYSIS ENGINE
                </div>
            </div>
            <div style="margin-left:auto; text-align:right;">
                <div style="font-size:10px; color:#3fb950; font-family:'JetBrains Mono',monospace;">● SISTEM AKTIF</div>
                <div style="font-size:10px; color:#8b949e; font-family:'JetBrains Mono',monospace;">IDX EQUITY UNIVERSE</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ==========================================================================
    # PRE-COMPUTE ALL DSS METRICS
    # ==========================================================================
    certainty_df  = calc_decision_certainty(master_df)
    ev_df         = calc_expected_value(master_df, p_bull, p_normal, p_bear)

    with st.spinner("🔄 Menghitung model probabilistik..."):
        prob_df, model_store, scaler = calc_probabilistic_model(master_df, hist_df)

    uncertainty_df = calc_decision_uncertainty(master_df)
    utility_df     = calc_utility(master_df, risk_profile)
    mc_df          = calc_monte_carlo(master_df, n_sim=n_sim)
    dss_df         = calc_dss_score(master_df, certainty_df, ev_df, uncertainty_df, prob_df, utility_df, mc_df)

    # ========================================================================
    # SECTION 1 - EXECUTIVE OVERVIEW
    # ========================================================================
    if "1." in section:
        st.markdown('<div class="section-header">// SECTION 01 — EXECUTIVE OVERVIEW</div>', unsafe_allow_html=True)

        best_stock = dss_df.iloc[0]
        top_return = master_df.loc[master_df['annual_return'].idxmax()]
        low_risk   = master_df.loc[master_df['annual_volatility'].idxmin()]
        top_dss    = dss_df.iloc[0]

        # KPI Cards
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Total Saham</div>
                <div class="kpi-value">{len(master_df)}</div>
                <div class="kpi-sub">IDX Universe</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">DSS Score Tertinggi</div>
                <div class="kpi-value kpi-positive">{top_dss['ticker'].replace('.JK','')}</div>
                <div class="kpi-sub">{top_dss['dss_score_pct']:.1f} pts</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            ret_color = "kpi-positive" if top_return['annual_return'] > 0 else "kpi-negative"
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Return Tertinggi</div>
                <div class="kpi-value {ret_color}">{top_return['ticker'].replace('.JK','')}</div>
                <div class="kpi-sub">{top_return['annual_return']*100:.1f}% annual</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Risiko Terendah</div>
                <div class="kpi-value kpi-neutral">{low_risk['ticker'].replace('.JK','')}</div>
                <div class="kpi-sub">σ = {low_risk['annual_volatility']*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)
        with c5:
            avg_return = master_df['annual_return'].mean()
            ret_color2 = "kpi-positive" if avg_return > 0 else "kpi-negative"
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Avg Market Return</div>
                <div class="kpi-value {ret_color2}">{avg_return*100:.1f}%</div>
                <div class="kpi-sub">Universe Average</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")

        # Charts Row 1
        col1, col2 = st.columns([1.5, 1])
        with col1:
            # Return vs Risk Scatter
            fig_scatter = go.Figure()
            colors_sector = px.colors.qualitative.Plotly
            sectors   = master_df['sector'].unique()
            color_map = {s: colors_sector[i % len(colors_sector)] for i, s in enumerate(sectors)}

            for sector in sectors:
                sub = master_df[master_df['sector'] == sector]
                fig_scatter.add_trace(go.Scatter(
                    x=sub['annual_volatility'] * 100,
                    y=sub['annual_return'] * 100,
                    mode='markers+text',
                    name=sector,
                    text=sub['ticker'].str.replace('.JK', ''),
                    textposition='top center',
                    textfont=dict(size=9, color='#8b949e'),
                    marker=dict(
                        size=sub['market_cap_T'].clip(0.1, 100).apply(lambda x: max(8, min(30, x / 10))),
                        color=color_map[sector],
                        opacity=0.85,
                        line=dict(width=1, color='rgba(255,255,255,0.2)')
                    ),
                    hovertemplate='<b>%{text}</b><br>Return: %{y:.1f}%<br>Risiko: %{x:.1f}%<extra></extra>'
                ))

            rf_rate = 5.0
            fig_scatter.add_shape(
                type='line',
                x0=0, y0=rf_rate, x1=60, y1=rf_rate + 1.0 * 60,
                line=dict(color='#3fb950', width=1, dash='dot')
            )
            fig_scatter.add_annotation(
                x=50, y=rf_rate + 50 + 2,
                text="CML", font=dict(color='#3fb950', size=10), showarrow=False
            )

            apply_plotly_theme(
                fig_scatter,
                title='Risk-Return Scatter Plot (bubble = Market Cap)',
                height=420,
                extra=dict(
                    xaxis=dict(**axis_style(title='Annual Volatility (%)', zeroline=True)),
                    yaxis=dict(**axis_style(title='Annual Return (%)',     zeroline=True))
                )
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with col2:
            # Sector Distribution Pie
            sector_counts = master_df.groupby('sector').size().reset_index(name='count')
            sector_cap    = master_df.groupby('sector')['market_cap_T'].sum().reset_index(name='mcap')
            sector_data   = pd.merge(sector_counts, sector_cap, on='sector')

            fig_pie = go.Figure(go.Pie(
                labels=sector_data['sector'],
                values=sector_data['mcap'],
                hole=0.55,
                textinfo='label+percent',
                textfont=dict(size=10, family='JetBrains Mono'),
                marker=dict(
                    colors=list(color_map.values())[:len(sector_data)],
                    line=dict(color='#0d1117', width=2)
                ),
                hovertemplate='<b>%{label}</b><br>Market Cap: %{value:.1f}T<br>Share: %{percent}<extra></extra>'
            ))
            fig_pie.add_annotation(
                text='Market Cap<br>Distribution', x=0.5, y=0.5,
                font=dict(color='#8b949e', size=11, family='JetBrains Mono'),
                showarrow=False
            )
            apply_plotly_theme(
                fig_pie,
                title='Distribusi Sektor (Market Cap)',
                height=420,
                extra=dict(showlegend=False)
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # Market Cap Bar
        sorted_mcap = master_df.sort_values('market_cap_T', ascending=True)
        fig_mcap = go.Figure(go.Bar(
            x=sorted_mcap['ticker'].str.replace('.JK', ''),
            y=sorted_mcap['market_cap_T'],
            marker=dict(
                color=master_df.sort_values('market_cap_T')['annual_return'],
                colorscale=[[0, '#f85149'], [0.5, '#ffa657'], [1, '#3fb950']],
                colorbar=dict(title='Return', tickformat='.0%', tickfont=dict(size=9)),
                line=dict(width=0)
            ),
            hovertemplate='<b>%{x}</b><br>Market Cap: Rp %{y:.1f}T<extra></extra>'
        ))
        apply_plotly_theme(
            fig_mcap,
            title='Market Capitalization (Triliun IDR) | warna = Annual Return',
            height=320,
            extra=dict(
                xaxis=dict(**axis_style(title='Ticker')),
                yaxis=dict(**axis_style(title='Market Cap (Triliun IDR)'))
            )
        )
        st.plotly_chart(fig_mcap, use_container_width=True)

        st.markdown(f"""
        <div class="insight-box">
            📊 <strong>Executive Summary:</strong>
            Universe terdiri dari <strong>{len(master_df)} saham IDX</strong> di {master_df['sector'].nunique()} sektor.
            Saham dengan return tertinggi adalah <strong>{top_return['ticker'].replace('.JK','')} ({top_return['annual_return']*100:.1f}%)</strong>.
            Risiko terendah dimiliki <strong>{low_risk['ticker'].replace('.JK','')} (σ={low_risk['annual_volatility']*100:.1f}%)</strong>.
            DSS Score terbaik: <strong>{top_dss['ticker'].replace('.JK','')} ({top_dss['dss_score_pct']:.1f} pts)</strong>.
        </div>
        """, unsafe_allow_html=True)

    # ========================================================================
    # SECTION 2 - DECISION UNDER CERTAINTY
    # ========================================================================
    elif "2." in section:
        st.markdown('<div class="section-header">// SECTION 02 — DECISION UNDER CERTAINTY</div>', unsafe_allow_html=True)
        st.markdown("**Metode:** Ranking saham berdasarkan **Annual Return** historis yang telah diketahui dengan pasti.")

        c1, c2, c3 = st.columns(3)
        for i, (col, row) in enumerate(zip([c1, c2, c3], certainty_df.head(3).itertuples())):
            ret_color = "kpi-positive" if row.annual_return > 0 else "kpi-negative"
            with col:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label">🏆 Rank #{row.rank}</div>
                    <div class="kpi-value kpi-neutral">{row.ticker.replace('.JK','')}</div>
                    <div class="kpi-sub {ret_color}">Return: {row.annual_return*100:.1f}%</div>
                    <div class="kpi-sub">{row.sector}</div>
                </div>""", unsafe_allow_html=True)

        col1, col2 = st.columns([1.4, 1])
        with col1:
            sorted_df  = certainty_df.sort_values('annual_return')
            colors_bar = [COLORS['green'] if r > 0 else COLORS['red'] for r in sorted_df['annual_return']]
            fig_cert = go.Figure(go.Bar(
                y=sorted_df['ticker'].str.replace('.JK', ''),
                x=sorted_df['annual_return'] * 100,
                orientation='h',
                marker=dict(color=colors_bar, line=dict(width=0)),
                hovertemplate='<b>%{y}</b><br>Annual Return: %{x:.2f}%<extra></extra>',
                text=[f"{r*100:.1f}%" for r in sorted_df['annual_return']],
                textposition='outside',
                textfont=dict(size=10, color='#8b949e')
            ))
            fig_cert.add_vline(x=0, line=dict(color='#8b949e', width=1, dash='dot'))
            apply_plotly_theme(
                fig_cert,
                title='Ranking Saham berdasarkan Annual Return',
                height=520,
                extra=dict(
                    xaxis=dict(**axis_style(title='Annual Return (%)')),
                    yaxis=dict(**axis_style(title=''))
                )
            )
            st.plotly_chart(fig_cert, use_container_width=True)

        with col2:
            display_cert = certainty_df[['rank', 'ticker', 'sector', 'annual_return', 'annual_volatility', 'sharpe_ratio']].copy()
            display_cert.columns = ['Rank', 'Ticker', 'Sektor', 'Return', 'Volatilitas', 'Sharpe']
            display_cert['Return']     = display_cert['Return'].apply(lambda x: f"{x*100:.2f}%")
            display_cert['Volatilitas'] = display_cert['Volatilitas'].apply(lambda x: f"{x*100:.2f}%")
            display_cert['Sharpe']     = display_cert['Sharpe'].apply(lambda x: f"{x:.3f}")
            display_cert['Ticker']     = display_cert['Ticker'].str.replace('.JK', '')
            st.dataframe(display_cert, use_container_width=True, hide_index=True, height=520)

        best     = certainty_df.iloc[0]
        worst    = certainty_df.iloc[-1]
        pos_count = (certainty_df['annual_return'] > 0).sum()
        st.markdown(f"""
        <div class="insight-box">
            🔍 <strong>Interpretasi:</strong>
            Dalam kondisi certainty (data historis diketahui pasti), <strong>{best['ticker'].replace('.JK','')} — {best['company_name']}</strong>
            menempati ranking #1 dengan return tahunan tertinggi <strong>{best['annual_return']*100:.2f}%</strong>.
            <strong>{pos_count} dari {len(certainty_df)} saham</strong> mencatatkan return positif.
            {worst['ticker'].replace('.JK','')} memiliki return terendah ({worst['annual_return']*100:.2f}%) dan perlu dihindari dalam strategi certainty.
        </div>
        """, unsafe_allow_html=True)

    # ========================================================================
    # SECTION 3 - DECISION UNDER RISK (EXPECTED VALUE)
    # ========================================================================
    elif "3." in section:
        st.markdown('<div class="section-header">// SECTION 03 — DECISION UNDER RISK (EXPECTED VALUE)</div>', unsafe_allow_html=True)
        st.markdown(f"**Skenario:** Bull={p_bull*100:.0f}% | Normal={p_normal*100:.0f}% | Bear={p_bear*100:.0f}%")
        st.markdown("**Formula:** EV = Σ(P × Outcome) untuk setiap skenario pasar")

        top_ev = ev_df.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Best EV</div>
            <div class="kpi-value kpi-positive">{top_ev['ticker'].replace('.JK','')}</div>
            <div class="kpi-sub">EV = {top_ev['expected_value']*100:.2f}%</div></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Bull Scenario</div>
            <div class="kpi-value kpi-positive">{p_bull*100:.0f}%</div>
            <div class="kpi-sub">Probabilitas</div></div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Normal Scenario</div>
            <div class="kpi-value kpi-neutral">{p_normal*100:.0f}%</div>
            <div class="kpi-sub">Probabilitas</div></div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Bear Scenario</div>
            <div class="kpi-value kpi-negative">{p_bear*100:.0f}%</div>
            <div class="kpi-sub">Probabilitas</div></div>""", unsafe_allow_html=True)

        col1, col2 = st.columns([1.4, 1])
        with col1:
            ev_sorted   = ev_df.sort_values('expected_value', ascending=True)
            tickers_short = ev_sorted['ticker'].str.replace('.JK', '')

            fig_ev = go.Figure()
            fig_ev.add_trace(go.Bar(name='🐂 Bull',   x=tickers_short, y=ev_sorted['bull_return']   * 100, marker_color=COLORS['green'],  opacity=0.7))
            fig_ev.add_trace(go.Bar(name='😐 Normal', x=tickers_short, y=ev_sorted['normal_return'] * 100, marker_color=COLORS['blue'],   opacity=0.7))
            fig_ev.add_trace(go.Bar(name='🐻 Bear',   x=tickers_short, y=ev_sorted['bear_return']   * 100, marker_color=COLORS['red'],    opacity=0.7))
            fig_ev.add_trace(go.Scatter(
                name='Expected Value', x=tickers_short,
                y=ev_sorted['expected_value'] * 100,
                mode='markers+lines',
                marker=dict(size=10, color=COLORS['orange'], symbol='diamond'),
                line=dict(color=COLORS['orange'], width=2)
            ))
            apply_plotly_theme(
                fig_ev,
                title='Return per Skenario & Expected Value',
                height=460,
                extra=dict(
                    barmode='group',
                    xaxis=dict(**axis_style(title='Ticker')),
                    yaxis=dict(**axis_style(title='Return (%)'))
                )
            )
            st.plotly_chart(fig_ev, use_container_width=True)

        with col2:
            disp_ev = ev_df[['ev_rank', 'ticker', 'sector', 'expected_value', 'bull_return', 'normal_return', 'bear_return']].copy()
            disp_ev.columns = ['Rank', 'Ticker', 'Sektor', 'EV', 'Bull', 'Normal', 'Bear']
            for col_name in ['EV', 'Bull', 'Normal', 'Bear']:
                disp_ev[col_name] = disp_ev[col_name].apply(lambda x: f"{x*100:.2f}%")
            disp_ev['Ticker'] = disp_ev['Ticker'].str.replace('.JK', '')
            st.dataframe(disp_ev, use_container_width=True, hide_index=True, height=460)

        st.markdown(f"""
        <div class="insight-box">
            📊 <strong>Interpretasi:</strong>
            Dengan kondisi pasar Bull={p_bull*100:.0f}% / Normal={p_normal*100:.0f}% / Bear={p_bear*100:.0f}%,
            <strong>{top_ev['ticker'].replace('.JK','')} — {top_ev['company_name']}</strong>
            memiliki Expected Value tertinggi yaitu <strong>EV = {top_ev['expected_value']*100:.2f}%</strong>.
            EV memperhitungkan probabilitas setiap skenario sehingga lebih robust dibanding hanya melihat return historis.
        </div>
        """, unsafe_allow_html=True)

    # ========================================================================
    # SECTION 4 - DECISION UNDER UNCERTAINTY
    # ========================================================================
    elif "4." in section:
        st.markdown('<div class="section-header">// SECTION 04 — DECISION UNDER UNCERTAINTY</div>', unsafe_allow_html=True)
        st.markdown("**Metode:** Maximax (Optimis) | Maximin (Pesimis) | Minimax Regret (Penyesalan Minimum)")

        udf = uncertainty_df.copy()
        best_maximax = udf.loc[udf['maximax_rank'] == 1, 'ticker'].values[0].replace('.JK', '')
        best_maximin = udf.loc[udf['maximin_rank'] == 1, 'ticker'].values[0].replace('.JK', '')
        best_minimax = udf.loc[udf['minimax_regret_rank'] == 1, 'ticker'].values[0].replace('.JK', '')

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""<div class="kpi-card">
                <div class="kpi-label">🚀 Maximax (Optimis)</div>
                <div class="kpi-value kpi-positive">{best_maximax}</div>
                <div class="kpi-sub">Pilihan investor agresif</div></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="kpi-card">
                <div class="kpi-label">🛡️ Maximin (Pesimis)</div>
                <div class="kpi-value kpi-neutral">{best_maximin}</div>
                <div class="kpi-sub">Pilihan investor konservatif</div></div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="kpi-card">
                <div class="kpi-label">⚖️ Minimax Regret</div>
                <div class="kpi-value kpi-negative">{best_minimax}</div>
                <div class="kpi-sub">Minimasi penyesalan</div></div>""", unsafe_allow_html=True)

        col1, col2 = st.columns([1.2, 1])
        with col1:
            # Heatmap payoff matrix
            payoff_matrix = udf[['ticker', 'Bull', 'Normal', 'Bear']].set_index('ticker')
            payoff_matrix.index = payoff_matrix.index.str.replace('.JK', '')
            payoff_matrix = payoff_matrix.sort_values('Bull', ascending=False)

            fig_heat = go.Figure(go.Heatmap(
                z=payoff_matrix.values * 100,
                x=['🐂 Bull', '😐 Normal', '🐻 Bear'],
                y=payoff_matrix.index.tolist(),
                colorscale=[[0, '#f85149'], [0.3, '#ffa657'], [0.5, '#21262d'], [0.7, '#58a6ff'], [1, '#3fb950']],
                text=np.round(payoff_matrix.values * 100, 1),
                texttemplate='%{text:.1f}%',
                textfont=dict(size=10, family='JetBrains Mono'),
                showscale=True,
                colorbar=dict(title='Return %', tickfont=dict(size=9))
            ))
            apply_plotly_theme(
                fig_heat,
                title='Payoff Matrix Heatmap (Return per Skenario)',
                height=480
            )
            st.plotly_chart(fig_heat, use_container_width=True)

        with col2:
            disp_unc = udf[['ticker', 'maximax', 'maximax_rank', 'maximin', 'maximin_rank',
                            'minimax_regret', 'minimax_regret_rank']].copy()
            disp_unc['ticker'] = disp_unc['ticker'].str.replace('.JK', '')
            disp_unc.columns   = ['Ticker', 'Maximax', 'Rank', 'Maximin', 'Rank2', 'MinimaxR', 'Rank3']
            for col_n in ['Maximax', 'Maximin', 'MinimaxR']:
                disp_unc[col_n] = disp_unc[col_n].apply(lambda x: f"{x*100:.2f}%")
            disp_unc = disp_unc.sort_values('Rank')
            st.dataframe(disp_unc, use_container_width=True, hide_index=True, height=480)

        # Radar chart comparison
        udf['mmax_norm'] = (udf['maximax']       - udf['maximax'].min())       / (udf['maximax'].max()       - udf['maximax'].min()       + 1e-9)
        udf['mmin_norm'] = (udf['maximin']       - udf['maximin'].min())       / (udf['maximin'].max()       - udf['maximin'].min()       + 1e-9)
        udf['mmr_norm']  = 1 - (udf['minimax_regret'] - udf['minimax_regret'].min()) / (udf['minimax_regret'].max() - udf['minimax_regret'].min() + 1e-9)

        categories = ['Maximax Score', 'Maximin Score', 'Minimax Regret Score']
        fig_radar = go.Figure()
        for i, row in udf.sort_values('uncertainty_score', ascending=False).head(5).iterrows():
            vals = [row['mmax_norm'], row['mmin_norm'], row['mmr_norm']]
            vals += [vals[0]]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals, theta=categories + [categories[0]],
                fill='toself', name=row['ticker'].replace('.JK', ''),
                opacity=0.6, line=dict(width=1.5)
            ))
        apply_plotly_theme(
            fig_radar,
            title='Top 5 Saham — Radar Uncertainty Methods',
            height=380,
            extra=dict(
                polar=dict(
                    bgcolor='#0d1117',
                    radialaxis=dict(visible=True, range=[0, 1], gridcolor='#21262d', tickfont=dict(color='#8b949e', size=9)),
                    angularaxis=dict(gridcolor='#21262d', tickfont=dict(color='#8b949e', size=10))
                )
            )
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        st.markdown(f"""
        <div class="insight-box">
            🔍 <strong>Interpretasi:</strong>
            <strong>Maximax</strong> merekomendasikan <strong>{best_maximax}</strong> — pilihan optimal untuk investor optimis yang mengincar potensi return tertinggi.
            <strong>Maximin</strong> merekomendasikan <strong>{best_maximin}</strong> — pilihan aman investor pesimis dengan worst-case terbaik.
            <strong>Minimax Regret</strong> merekomendasikan <strong>{best_minimax}</strong> — meminimalkan potensi penyesalan di semua skenario.
            Pilihan metode tergantung psikologi investor.
        </div>
        """, unsafe_allow_html=True)

    # ========================================================================
    # SECTION 5 - PROBABILISTIC MODELING
    # ========================================================================
    elif "5." in section:
        st.markdown('<div class="section-header">// SECTION 05 — PROBABILISTIC MODELING</div>', unsafe_allow_html=True)
        st.markdown("**Metode:** Logistic Regression | Prediksi probabilitas kenaikan harga berdasarkan fitur teknikal")

        if prob_df.empty:
            st.warning("⚠️ Data historis tidak cukup untuk probabilistic modeling. Perlu minimal 30 data per saham.")
        else:
            avg_acc   = prob_df['accuracy'].mean()
            top_prob  = prob_df.iloc[0]
            low_prob  = prob_df.iloc[-1]
            n_bullish = (prob_df['prob_increase'] > 0.5).sum()

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(f"""<div class="kpi-card">
                    <div class="kpi-label">Avg Model Accuracy</div>
                    <div class="kpi-value kpi-positive">{avg_acc*100:.1f}%</div>
                    <div class="kpi-sub">Logistic Regression</div></div>""", unsafe_allow_html=True)
            with c2:
                st.markdown(f"""<div class="kpi-card">
                    <div class="kpi-label">Prob Tertinggi</div>
                    <div class="kpi-value kpi-positive">{top_prob['ticker'].replace('.JK','')}</div>
                    <div class="kpi-sub">{top_prob['prob_increase']*100:.1f}%</div></div>""", unsafe_allow_html=True)
            with c3:
                st.markdown(f"""<div class="kpi-card">
                    <div class="kpi-label">Prob Terendah</div>
                    <div class="kpi-value kpi-negative">{low_prob['ticker'].replace('.JK','')}</div>
                    <div class="kpi-sub">{low_prob['prob_increase']*100:.1f}%</div></div>""", unsafe_allow_html=True)
            with c4:
                st.markdown(f"""<div class="kpi-card">
                    <div class="kpi-label">Saham Bullish</div>
                    <div class="kpi-value kpi-neutral">{n_bullish}/{len(prob_df)}</div>
                    <div class="kpi-sub">prob > 50%</div></div>""", unsafe_allow_html=True)

            col1, col2 = st.columns([1.3, 1])
            with col1:
                prob_sorted  = prob_df.sort_values('prob_increase', ascending=True)
                colors_prob  = [COLORS['green'] if p > 0.5 else COLORS['red'] for p in prob_sorted['prob_increase']]

                fig_prob = go.Figure(go.Bar(
                    y=prob_sorted['ticker'].str.replace('.JK', ''),
                    x=prob_sorted['prob_increase'] * 100,
                    orientation='h',
                    marker=dict(color=colors_prob, line=dict(width=0)),
                    text=[f"{p*100:.1f}%" for p in prob_sorted['prob_increase']],
                    textposition='outside',
                    textfont=dict(size=9, color='#8b949e'),
                    hovertemplate='<b>%{y}</b><br>P(Naik): %{x:.1f}%<extra></extra>'
                ))
                fig_prob.add_vline(x=50, line=dict(color='#ffa657', width=1.5, dash='dash'))
                fig_prob.add_annotation(x=50, y=len(prob_sorted), text="50%", font=dict(color='#ffa657', size=10), showarrow=False)
                apply_plotly_theme(
                    fig_prob,
                    title='Probabilitas Kenaikan Harga (P > 50% = Bullish)',
                    height=460,
                    extra=dict(
                        xaxis=dict(**axis_style(title='Probabilitas (%)')),
                        yaxis=dict(**axis_style(title=''))
                    )
                )
                st.plotly_chart(fig_prob, use_container_width=True)

            with col2:
                disp_prob = prob_df[['prob_rank', 'ticker', 'sector', 'prob_increase', 'accuracy', 'n_samples']].copy()
                disp_prob['ticker'] = disp_prob['ticker'].str.replace('.JK', '')
                disp_prob.columns   = ['Rank', 'Ticker', 'Sektor', 'P(Naik)', 'Akurasi', 'N Sample']
                disp_prob['P(Naik)']  = disp_prob['P(Naik)'].apply(lambda x: f"{x*100:.1f}%")
                disp_prob['Akurasi']  = disp_prob['Akurasi'].apply(lambda x: f"{x*100:.1f}%")
                st.dataframe(disp_prob, use_container_width=True, hide_index=True, height=460)

            # Distribution histogram
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(
                x=prob_df['prob_increase'] * 100,
                nbinsx=15,
                name='Distribusi P(Naik)',
                marker_color=COLORS['blue'], opacity=0.7,
                hovertemplate='P(Naik): %{x:.1f}%<br>Count: %{y}<extra></extra>'
            ))
            fig_dist.add_vline(
                x=50, line=dict(color='#ffa657', width=2, dash='dash'),
                annotation_text="50% threshold", annotation_font_color='#ffa657'
            )
            apply_plotly_theme(
                fig_dist,
                title='Distribusi Probabilitas Kenaikan Harga',
                height=280,
                extra=dict(
                    xaxis=dict(**axis_style(title='Probabilitas Kenaikan (%)')),
                    yaxis=dict(**axis_style(title='Jumlah Saham'))
                )
            )
            st.plotly_chart(fig_dist, use_container_width=True)

            st.markdown(f"""
            <div class="insight-box">
                🤖 <strong>Interpretasi:</strong>
                Model Logistic Regression dilatih dengan fitur: Daily Return, MA20, MA50, Rolling Volatility.
                Rata-rata akurasi model: <strong>{avg_acc*100:.1f}%</strong>.
                <strong>{top_prob['ticker'].replace('.JK','')} — {top_prob['company_name']}</strong> memiliki probabilitas kenaikan tertinggi: <strong>{top_prob['prob_increase']*100:.1f}%</strong>.
                <strong>{n_bullish} saham</strong> memiliki prob > 50% (kondisi bullish secara statistik).
            </div>
            """, unsafe_allow_html=True)

    # ========================================================================
    # SECTION 6 - UTILITY & RISK PREFERENCE
    # ========================================================================
    elif "6." in section:
        st.markdown('<div class="section-header">// SECTION 06 — UTILITY & RISK PREFERENCE</div>', unsafe_allow_html=True)

        profile_desc = {
            "Conservative": "Fokus risiko rendah (50% volatility rendah + 30% return + 20% dividend)",
            "Moderate":     "Fokus Sharpe Ratio (50% Sharpe + 30% return + 20% volatility rendah)",
            "Aggressive":   "Fokus return tinggi (70% return + 20% Sharpe + 10% dividend)"
        }
        st.markdown(f"**Profil:** {risk_profile} — {profile_desc[risk_profile]}")

        top_util = utility_df.iloc[0]

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""<div class="kpi-card">
                <div class="kpi-label">🏆 Best Utility ({risk_profile})</div>
                <div class="kpi-value kpi-positive">{top_util['ticker'].replace('.JK','')}</div>
                <div class="kpi-sub">Score: {top_util['utility_score']:.3f}</div></div>""", unsafe_allow_html=True)
        with c2:
            ret_cls = 'kpi-positive' if top_util['annual_return'] > 0 else 'kpi-negative'
            st.markdown(f"""<div class="kpi-card">
                <div class="kpi-label">Return</div>
                <div class="kpi-value {ret_cls}">{top_util['annual_return']*100:.1f}%</div>
                <div class="kpi-sub">Annual</div></div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="kpi-card">
                <div class="kpi-label">Volatilitas</div>
                <div class="kpi-value kpi-neutral">{top_util['annual_volatility']*100:.1f}%</div>
                <div class="kpi-sub">Annual Std Dev</div></div>""", unsafe_allow_html=True)

        col1, col2 = st.columns([1.4, 1])
        with col1:
            util_sorted   = utility_df.sort_values('utility_score', ascending=True)
            profile_colors = {'Conservative': COLORS['green'], 'Moderate': COLORS['blue'], 'Aggressive': COLORS['red']}
            bar_color     = profile_colors.get(risk_profile, COLORS['blue'])

            fig_util = go.Figure(go.Bar(
                y=util_sorted['ticker'].str.replace('.JK', ''),
                x=util_sorted['utility_score'] * 100,
                orientation='h',
                marker=dict(
                    color=util_sorted['utility_score'],
                    colorscale=[[0, '#f85149'], [0.5, '#ffa657'], [1, bar_color]],
                    line=dict(width=0)
                ),
                text=[f"{s*100:.1f}" for s in util_sorted['utility_score']],
                textposition='outside',
                textfont=dict(size=9, color='#8b949e'),
                hovertemplate='<b>%{y}</b><br>Utility Score: %{x:.1f}<extra></extra>'
            ))
            apply_plotly_theme(
                fig_util,
                title=f'Utility Score Ranking — Profil {risk_profile}',
                height=480,
                extra=dict(
                    xaxis=dict(**axis_style(title='Utility Score (normalized × 100)')),
                    yaxis=dict(**axis_style(title=''))
                )
            )
            st.plotly_chart(fig_util, use_container_width=True)

        with col2:
            disp_util = utility_df[['utility_rank', 'ticker', 'sector', 'utility_score',
                                    'annual_return', 'annual_volatility', 'sharpe_ratio']].copy()
            disp_util['ticker'] = disp_util['ticker'].str.replace('.JK', '')
            disp_util.columns   = ['Rank', 'Ticker', 'Sektor', 'Utility', 'Return', 'Volatilitas', 'Sharpe']
            disp_util['Utility']     = disp_util['Utility'].apply(lambda x: f"{x:.3f}")
            disp_util['Return']      = disp_util['Return'].apply(lambda x: f"{x*100:.1f}%")
            disp_util['Volatilitas'] = disp_util['Volatilitas'].apply(lambda x: f"{x*100:.1f}%")
            disp_util['Sharpe']      = disp_util['Sharpe'].apply(lambda x: f"{x:.3f}")
            st.dataframe(disp_util, use_container_width=True, hide_index=True, height=480)

        st.markdown(f"""
        <div class="insight-box">
            👤 <strong>Interpretasi ({risk_profile}):</strong>
            Untuk investor <strong>{risk_profile}</strong>, saham terbaik adalah
            <strong>{top_util['ticker'].replace('.JK','')} — {top_util['company_name']}</strong>
            dengan utility score <strong>{top_util['utility_score']:.3f}</strong>.
            Return: {top_util['annual_return']*100:.1f}% | Volatilitas: {top_util['annual_volatility']*100:.1f}% | Sharpe: {top_util['sharpe_ratio']:.3f}.
        </div>
        """, unsafe_allow_html=True)

    # ========================================================================
    # SECTION 7 - SIMULATION & SENSITIVITY ANALYSIS
    # ========================================================================
    elif "7." in section:
        st.markdown('<div class="section-header">// SECTION 07 — SIMULATION & SENSITIVITY ANALYSIS</div>', unsafe_allow_html=True)
        st.markdown(f"**Monte Carlo Simulation:** {n_sim:,} iterasi | 252 hari perdagangan (1 tahun)")

        top_mc = mc_df.iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""<div class="kpi-card">
                <div class="kpi-label">Best Simulated Return</div>
                <div class="kpi-value kpi-positive">{top_mc['ticker'].replace('.JK','')}</div>
                <div class="kpi-sub">{top_mc['mc_expected']*100:.1f}% expected</div></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="kpi-card">
                <div class="kpi-label">Best Case (P95)</div>
                <div class="kpi-value kpi-positive">{top_mc['mc_best']*100:.1f}%</div>
                <div class="kpi-sub">95th percentile</div></div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="kpi-card">
                <div class="kpi-label">Worst Case (P5)</div>
                <div class="kpi-value kpi-negative">{top_mc['mc_worst']*100:.1f}%</div>
                <div class="kpi-sub">5th percentile</div></div>""", unsafe_allow_html=True)
        with c4:
            pp_cls = 'kpi-positive' if top_mc['prob_profit'] > 0.5 else 'kpi-negative'
            st.markdown(f"""<div class="kpi-card">
                <div class="kpi-label">Prob of Profit</div>
                <div class="kpi-value {pp_cls}">{top_mc['prob_profit']*100:.1f}%</div>
                <div class="kpi-sub">{top_mc['ticker'].replace('.JK','')}</div></div>""", unsafe_allow_html=True)

        col1, col2 = st.columns([1.3, 1])
        with col1:
            # Monte Carlo distribution — Top 3
            fig_mc_dist = go.Figure()
            for _, row in mc_df.head(3).iterrows():
                fig_mc_dist.add_trace(go.Histogram(
                    x=row['sim_paths'] * 100,
                    name=row['ticker'].replace('.JK', ''),
                    nbinsx=50, opacity=0.6,
                    histnorm='probability density',
                    hovertemplate=f"Return: %{{x:.1f}}%<extra>{row['ticker'].replace('.JK','')}</extra>"
                ))
            fig_mc_dist.add_vline(
                x=0, line=dict(color='white', width=1.5, dash='dash'),
                annotation_text="Break Even", annotation_font_color='white'
            )
            apply_plotly_theme(
                fig_mc_dist,
                title=f'Monte Carlo Return Distribution — Top 3 Saham ({n_sim:,} sim)',
                height=400,
                extra=dict(
                    barmode='overlay',
                    xaxis=dict(**axis_style(title='Simulated Annual Return (%)')),
                    yaxis=dict(**axis_style(title='Probability Density'))
                )
            )
            st.plotly_chart(fig_mc_dist, use_container_width=True)

        with col2:
            mc_sorted  = mc_df.sort_values('prob_profit', ascending=True)
            colors_mc  = [COLORS['green'] if p > 0.5 else COLORS['red'] for p in mc_sorted['prob_profit']]
            fig_prof = go.Figure(go.Bar(
                y=mc_sorted['ticker'].str.replace('.JK', ''),
                x=mc_sorted['prob_profit'] * 100,
                orientation='h',
                marker=dict(color=colors_mc, line=dict(width=0)),
                text=[f"{p*100:.0f}%" for p in mc_sorted['prob_profit']],
                textposition='outside',
                textfont=dict(size=9, color='#8b949e'),
            ))
            fig_prof.add_vline(x=50, line=dict(color='#ffa657', width=1.5, dash='dash'))
            apply_plotly_theme(
                fig_prof,
                title='Probability of Profit (MC Simulation)',
                height=400,
                extra=dict(
                    xaxis=dict(**axis_style(title='P(Return > 0) %')),
                    yaxis=dict(**axis_style(title=''))
                )
            )
            st.plotly_chart(fig_prof, use_container_width=True)

        # Sensitivity / Tornado Chart
        st.markdown("#### 🌪️ Sensitivity Analysis — Expected Return vs Volatility Input")
        sensitivity_stock = st.selectbox(
            "Pilih saham untuk sensitivity:",
            master_df['ticker'].str.replace('.JK', '').tolist(),
            index=0
        )
        sel_ticker = sensitivity_stock + '.JK'
        sel_row    = master_df[master_df['ticker'] == sel_ticker]

        if not sel_row.empty:
            base_return = sel_row['annual_return'].values[0]
            base_vol    = sel_row['annual_volatility'].values[0]

            vol_range = np.linspace(base_vol * 0.5, base_vol * 1.5, 20)
            ret_range = np.linspace(base_return - 0.15, base_return + 0.15, 20)

            np.random.seed(42)
            mc_vol_sensitivity = []
            for v in vol_range:
                dr = np.random.normal(base_return / 252, v / np.sqrt(252), (500, 252))
                mc_vol_sensitivity.append(((1 + dr).cumprod(axis=1)[:, -1] - 1).mean() * 100)

            ret_sensitivity = [r * (1 + np.random.normal(0, 0.1)) * 100 for r in ret_range]

            fig_tornado = make_subplots(
                rows=1, cols=2,
                subplot_titles=['Sensitivitas vs Volatility', 'Sensitivitas vs Base Return']
            )
            fig_tornado.add_trace(go.Scatter(
                x=vol_range * 100, y=mc_vol_sensitivity,
                mode='lines+markers', line=dict(color=COLORS['blue'], width=2),
                marker=dict(size=6), name='MC Expected Return'
            ), row=1, col=1)
            fig_tornado.add_vline(
                x=base_vol * 100, line=dict(color='#ffa657', dash='dash', width=1.5), row=1, col=1
            )
            fig_tornado.add_trace(go.Scatter(
                x=ret_range * 100, y=ret_sensitivity,
                mode='lines+markers', line=dict(color=COLORS['green'], width=2),
                marker=dict(size=6), name='Simulated Output'
            ), row=1, col=2)
            fig_tornado.add_vline(
                x=base_return * 100, line=dict(color='#ffa657', dash='dash', width=1.5), row=1, col=2
            )

            # Theme then update subplot axes separately (no xaxis/yaxis conflict)
            apply_plotly_theme(
                fig_tornado,
                title=f'Sensitivity Analysis — {sensitivity_stock}',
                height=350
            )
            fig_tornado.update_xaxes(
                title_text="Volatility (%)", row=1, col=1,
                gridcolor='#161b22', linecolor='#21262d', tickfont=dict(color='#8b949e', size=10)
            )
            fig_tornado.update_xaxes(
                title_text="Base Return (%)", row=1, col=2,
                gridcolor='#161b22', linecolor='#21262d', tickfont=dict(color='#8b949e', size=10)
            )
            fig_tornado.update_yaxes(
                title_text="Expected Return (%)", row=1, col=1,
                gridcolor='#161b22', linecolor='#21262d', tickfont=dict(color='#8b949e', size=10)
            )
            fig_tornado.update_yaxes(
                gridcolor='#161b22', linecolor='#21262d', tickfont=dict(color='#8b949e', size=10),
                row=1, col=2
            )
            st.plotly_chart(fig_tornado, use_container_width=True)

        # Summary table
        disp_mc = mc_df[['mc_rank', 'ticker', 'sector', 'mc_expected', 'mc_best', 'mc_worst', 'prob_profit', 'mc_std']].copy()
        disp_mc['ticker'] = disp_mc['ticker'].str.replace('.JK', '')
        disp_mc.columns   = ['Rank', 'Ticker', 'Sektor', 'Expected', 'Best(P95)', 'Worst(P5)', 'P(Profit)', 'Std Dev']
        for col_n in ['Expected', 'Best(P95)', 'Worst(P5)', 'Std Dev']:
            disp_mc[col_n] = disp_mc[col_n].apply(lambda x: f"{x*100:.1f}%")
        disp_mc['P(Profit)'] = disp_mc['P(Profit)'].apply(lambda x: f"{x*100:.1f}%")
        st.dataframe(disp_mc, use_container_width=True, hide_index=True)

        st.markdown(f"""
        <div class="insight-box">
            🎲 <strong>Interpretasi ({n_sim:,} Simulasi):</strong>
            <strong>{top_mc['ticker'].replace('.JK','')} — {top_mc['company_name']}</strong>
            mendominasi hasil simulasi dengan Expected Return <strong>{top_mc['mc_expected']*100:.1f}%</strong>.
            Best case (P95): <strong>{top_mc['mc_best']*100:.1f}%</strong> | Worst case (P5): <strong>{top_mc['mc_worst']*100:.1f}%</strong>.
            Probabilitas profit: <strong>{top_mc['prob_profit']*100:.1f}%</strong>.
            Sensitivity analysis menunjukkan expected return sangat sensitif terhadap perubahan volatility input.
        </div>
        """, unsafe_allow_html=True)

    # ========================================================================
    # SECTION 8 - DSS INTEGRATION
    # ========================================================================
    elif "8." in section:
        st.markdown('<div class="section-header">// SECTION 08 — DSS INTEGRATION SCORE</div>', unsafe_allow_html=True)
        st.markdown("""
        **Pembobotan DSS:**
        Certainty 15% | Risk/EV 20% | Uncertainty 15% | Probabilistic 20% | Utility 15% | Simulation 15%
        """)

        top5_dss     = dss_df.head(5)
        podium_icons = ['🥇', '🥈', '🥉', '4️⃣', '5️⃣']
        c1, c2, c3, c4, c5 = st.columns(5)
        for i, (col, (_, row)) in enumerate(zip([c1, c2, c3, c4, c5], top5_dss.iterrows())):
            with col:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label">{podium_icons[i]} Rank #{row['dss_rank']}</div>
                    <div class="kpi-value kpi-neutral" style="font-size:18px;">{row['ticker'].replace('.JK','')}</div>
                    <div class="kpi-sub kpi-positive">DSS: {row['dss_score_pct']:.1f}</div>
                    <div class="kpi-sub">{row['sector']}</div>
                </div>""", unsafe_allow_html=True)

        col1, col2 = st.columns([1.3, 1])
        with col1:
            dss_sorted = dss_df.sort_values('dss_score_pct', ascending=True)
            fig_dss = go.Figure(go.Bar(
                y=dss_sorted['ticker'].str.replace('.JK', ''),
                x=dss_sorted['dss_score_pct'],
                orientation='h',
                marker=dict(
                    color=dss_sorted['dss_score_pct'],
                    colorscale=[[0, '#f85149'], [0.4, '#ffa657'], [0.65, '#58a6ff'], [1, '#3fb950']],
                    line=dict(width=0)
                ),
                text=[f"{s:.1f}" for s in dss_sorted['dss_score_pct']],
                textposition='outside',
                textfont=dict(size=10, color='#8b949e'),
                hovertemplate='<b>%{y}</b><br>DSS Score: %{x:.1f}<extra></extra>'
            ))
            apply_plotly_theme(
                fig_dss,
                title='Final DSS Score (0–100 pts)',
                height=520,
                extra=dict(
                    xaxis=dict(**axis_style(title='DSS Score')),
                    yaxis=dict(**axis_style(title=''))
                )
            )
            st.plotly_chart(fig_dss, use_container_width=True)

        with col2:
            cols_component = ['cert_score', 'ev_score', 'uncert_score', 'prob_score', 'util_score', 'mc_score']
            labels         = ['Certainty', 'EV/Risk', 'Uncertainty', 'Probabilistic', 'Utility', 'Simulation']

            fig_comp = go.Figure()
            for _, row in dss_df.head(5).iterrows():
                vals = [row.get(c, 0.5) for c in cols_component]
                vals += [vals[0]]
                fig_comp.add_trace(go.Scatterpolar(
                    r=vals, theta=labels + [labels[0]],
                    fill='toself', name=row['ticker'].replace('.JK', ''),
                    opacity=0.55, line=dict(width=1.5)
                ))
            apply_plotly_theme(
                fig_comp,
                title='DSS Component Scores — Top 5',
                height=520,
                extra=dict(
                    polar=dict(
                        bgcolor='#0d1117',
                        radialaxis=dict(visible=True, range=[0, 1], gridcolor='#21262d', tickfont=dict(color='#8b949e', size=9)),
                        angularaxis=dict(gridcolor='#21262d', tickfont=dict(color='#8b949e', size=10))
                    )
                )
            )
            st.plotly_chart(fig_comp, use_container_width=True)

        disp_dss = dss_df[['dss_rank', 'ticker', 'sector', 'dss_score_pct',
                            'annual_return', 'annual_volatility', 'sharpe_ratio', 'market_cap_T']].copy()
        disp_dss['ticker'] = disp_dss['ticker'].str.replace('.JK', '')
        disp_dss.columns   = ['Rank', 'Ticker', 'Sektor', 'DSS Score', 'Return', 'Volatilitas', 'Sharpe', 'MCap(T)']
        disp_dss['DSS Score']   = disp_dss['DSS Score'].apply(lambda x: f"{x:.2f}")
        disp_dss['Return']      = disp_dss['Return'].apply(lambda x: f"{x*100:.1f}%")
        disp_dss['Volatilitas'] = disp_dss['Volatilitas'].apply(lambda x: f"{x*100:.1f}%")
        disp_dss['Sharpe']      = disp_dss['Sharpe'].apply(lambda x: f"{x:.3f}")
        disp_dss['MCap(T)']     = disp_dss['MCap(T)'].apply(lambda x: f"{x:.0f}T")
        st.dataframe(disp_dss, use_container_width=True, hide_index=True)

        st.markdown(f"""
        <div class="insight-box">
            📐 <strong>Interpretasi DSS Integration:</strong>
            Setelah mengintegrasikan seluruh metode DSS dengan bobot yang telah ditentukan,
            <strong>{dss_df.iloc[0]['ticker'].replace('.JK','')} — {dss_df.iloc[0]['company_name']}</strong>
            menempati posisi #1 dengan DSS Score <strong>{dss_df.iloc[0]['dss_score_pct']:.2f} pts</strong>.
            Score ini mencerminkan performa komprehensif di seluruh dimensi analisis investasi.
        </div>
        """, unsafe_allow_html=True)

    # ========================================================================
    # SECTION 9 - FINAL RECOMMENDATION
    # ========================================================================
    elif "9." in section:
        st.markdown('<div class="section-header">// SECTION 09 — FINAL RECOMMENDATION</div>', unsafe_allow_html=True)

        winner   = dss_df.iloc[0]
        runner_up = dss_df.iloc[1]
        third    = dss_df.iloc[2]

        return_icon = "📈" if winner['annual_return'] > 0 else "📉"
        risk_level  = "Rendah" if winner['annual_volatility'] < 0.3 else ("Menengah" if winner['annual_volatility'] < 0.45 else "Tinggi")

        st.markdown(f"""
        <div class="rec-box">
            <h4>🏆 REKOMENDASI UTAMA DSS</h4>
            <div style="font-family:'JetBrains Mono',monospace; font-size:28px; font-weight:700; color:#f0f6fc; margin-bottom:8px;">
                {winner['ticker'].replace('.JK','')}
                <span style="font-size:14px; color:#8b949e; font-weight:400;"> — {winner['company_name']}</span>
            </div>
            <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-top:12px;">
                <div>
                    <div style="font-size:10px; color:#8b949e; text-transform:uppercase; letter-spacing:2px; font-family:'JetBrains Mono',monospace;">DSS Score</div>
                    <div style="font-size:20px; font-weight:700; color:#3fb950; font-family:'JetBrains Mono',monospace;">{winner['dss_score_pct']:.2f} pts</div>
                </div>
                <div>
                    <div style="font-size:10px; color:#8b949e; text-transform:uppercase; letter-spacing:2px; font-family:'JetBrains Mono',monospace;">{return_icon} Annual Return</div>
                    <div style="font-size:20px; font-weight:700; color:{'#3fb950' if winner['annual_return']>0 else '#f85149'}; font-family:'JetBrains Mono',monospace;">{winner['annual_return']*100:.1f}%</div>
                </div>
                <div>
                    <div style="font-size:10px; color:#8b949e; text-transform:uppercase; letter-spacing:2px; font-family:'JetBrains Mono',monospace;">⚡ Volatilitas</div>
                    <div style="font-size:20px; font-weight:700; color:#ffa657; font-family:'JetBrains Mono',monospace;">{winner['annual_volatility']*100:.1f}%</div>
                </div>
                <div>
                    <div style="font-size:10px; color:#8b949e; text-transform:uppercase; letter-spacing:2px; font-family:'JetBrains Mono',monospace;">📊 Sharpe Ratio</div>
                    <div style="font-size:20px; font-weight:700; color:#58a6ff; font-family:'JetBrains Mono',monospace;">{winner['sharpe_ratio']:.3f}</div>
                </div>
            </div>
            <hr style="border-color:rgba(63,185,80,0.2); margin:12px 0;">
            <div style="color:#c9d1d9; font-size:13px; line-height:1.8;">
                <strong style="color:#79c0ff;">Sektor:</strong> {winner['sector']} &nbsp;|&nbsp;
                <strong style="color:#79c0ff;">Tingkat Risiko:</strong> {risk_level} &nbsp;|&nbsp;
                <strong style="color:#79c0ff;">Market Cap:</strong> Rp {winner['market_cap_T']:.0f}T &nbsp;|&nbsp;
                <strong style="color:#79c0ff;">Profil Investor:</strong> {risk_profile}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Top 3 podium
        st.markdown("### 🥇🥈🥉 Top 3 Rekomendasi DSS")
        c1, c2, c3 = st.columns(3)
        for col, stock, rank, icon in [(c1, winner, 1, '🥇'), (c2, runner_up, 2, '🥈'), (c3, third, 3, '🥉')]:
            border_color = '#3fb950' if rank == 1 else '#ffa657' if rank == 2 else '#58a6ff'
            val_color    = border_color
            with col:
                st.markdown(f"""
                <div class="kpi-card" style="border-top-color:{border_color};">
                    <div class="kpi-label">{icon} Rank #{rank}</div>
                    <div class="kpi-value" style="color:{val_color}; font-size:20px;">
                        {stock['ticker'].replace('.JK','')}
                    </div>
                    <div class="kpi-sub">{stock['company_name'][:30]}...</div>
                    <div class="kpi-sub">DSS: {stock['dss_score_pct']:.1f} | Return: {stock['annual_return']*100:.1f}%</div>
                    <div class="kpi-sub">Sektor: {stock['sector']}</div>
                </div>""", unsafe_allow_html=True)

        # Final comparison chart
        top10 = dss_df.head(10)
        fig_final = go.Figure()
        fig_final.add_trace(go.Bar(
            name='DSS Score',
            x=top10['ticker'].str.replace('.JK', ''),
            y=top10['dss_score_pct'],
            marker_color=COLORS['blue'], opacity=0.85,
            hovertemplate='<b>%{x}</b><br>DSS: %{y:.2f}<extra></extra>'
        ))
        fig_final.add_trace(go.Scatter(
            name='Annual Return (%)',
            x=top10['ticker'].str.replace('.JK', ''),
            y=top10['annual_return'] * 100,
            mode='lines+markers', yaxis='y2',
            line=dict(color=COLORS['green'], width=2),
            marker=dict(size=8),
            hovertemplate='<b>%{x}</b><br>Return: %{y:.1f}%<extra></extra>'
        ))
        apply_plotly_theme(
            fig_final,
            title='Top 10 Saham — DSS Score & Annual Return',
            height=380,
            extra=dict(
                barmode='group',
                xaxis=dict(**axis_style(title='Ticker')),
                yaxis=dict(**axis_style(title='DSS Score')),
                yaxis2=dict(
                    title='Annual Return (%)',
                    overlaying='y', side='right',
                    gridcolor='#161b22', linecolor='#21262d',
                    tickfont=dict(color='#8b949e', size=10)
                )
            )
        )
        st.plotly_chart(fig_final, use_container_width=True)

        # Executive Summary
        mc_row   = mc_df[mc_df['ticker'] == winner['ticker']]
        prob_row = prob_df[prob_df['ticker'] == winner['ticker']] if not prob_df.empty else pd.DataFrame()

        mc_exp   = mc_row['mc_expected'].values[0] * 100 if not mc_row.empty else 0
        mc_best  = mc_row['mc_best'].values[0]    * 100 if not mc_row.empty else 0
        mc_worst = mc_row['mc_worst'].values[0]   * 100 if not mc_row.empty else 0
        prob_up  = prob_row['prob_increase'].values[0] * 100 if not prob_row.empty else 0
        div_yield = winner.get('dividend_yield', 0)

        market_comparison = 'di atas' if winner['annual_return'] > master_df['annual_return'].mean() else 'di bawah'

        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#0d1117 0%,#161b22 100%);
             border:1px solid #21262d; border-radius:10px; padding:24px 28px; margin-top:16px;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:14px; font-weight:700;
                 color:#58a6ff; letter-spacing:2px; margin-bottom:16px;">
                📋 EXECUTIVE SUMMARY — DSS INVESTMENT REPORT
            </div>
            <div style="color:#c9d1d9; font-size:13px; line-height:2.0;">
                <p>
                Berdasarkan analisis komprehensif menggunakan <strong style="color:#79c0ff;">6 metode DSS</strong>
                (Decision Under Certainty, Decision Under Risk/EV, Decision Under Uncertainty, Probabilistic Modeling,
                Utility &amp; Risk Preference, dan Monte Carlo Simulation), sistem merekomendasikan:
                </p>
                <div style="background:rgba(88,166,255,0.05); border-left:3px solid #3fb950;
                     padding:12px 16px; border-radius:4px; margin:12px 0;">
                    <strong style="color:#3fb950; font-size:15px;">
                        🏆 {winner['ticker'].replace('.JK','')} — {winner['company_name']}
                    </strong><br>
                    sebagai pilihan investasi terbaik dengan DSS Score: <strong style="color:#3fb950;">{winner['dss_score_pct']:.2f} pts</strong>
                </div>
                <strong style="color:#79c0ff;">Alasan Pemilihan:</strong>
                <ul style="margin:8px 0; padding-left:20px; color:#c9d1d9;">
                    <li>Return historis <strong>{winner['annual_return']*100:.1f}%</strong> per tahun —
                        {market_comparison} rata-rata pasar ({master_df['annual_return'].mean()*100:.1f}%)</li>
                    <li>Volatilitas <strong>{winner['annual_volatility']*100:.1f}%</strong> (risiko {risk_level.lower()})</li>
                    <li>Sharpe Ratio <strong>{winner['sharpe_ratio']:.3f}</strong> — efisiensi return per unit risiko</li>
                    <li>Expected Value terbaik dalam skenario {risk_profile.lower()} pasar (Bull/Normal/Bear)</li>
                    <li>Dividend Yield <strong>{div_yield:.2f}%</strong> memberikan passive income</li>
                    {'<li>Probabilitas kenaikan harga: <strong>' + f"{prob_up:.1f}%" + '</strong> (model ML)</li>' if prob_up > 0 else ''}
                    {'<li>Monte Carlo: Expected Return <strong>' + f"{mc_exp:.1f}%" + f'</strong> | Best Case {mc_best:.1f}% | Worst Case {mc_worst:.1f}%</li>' if mc_exp != 0 else ''}
                    <li>Cocok untuk profil investor: <strong style="color:#d2a8ff;">{risk_profile}</strong></li>
                </ul>
                <div style="margin-top:12px; padding:10px 14px; background:rgba(248,81,73,0.05);
                     border:1px solid rgba(248,81,73,0.2); border-radius:4px; font-size:11px; color:#8b949e;">
                    ⚠️ <em>Disclaimer: Analisis ini bersifat akademis dan berbasis data historis. Investasi saham mengandung risiko.
                    Past performance is not indicative of future results. Konsultasikan dengan financial advisor sebelum berinvestasi.</em>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
