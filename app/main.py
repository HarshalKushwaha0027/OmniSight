import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc, precision_recall_curve

# Page Config
st.set_page_config(page_title="OmniSight - Early Warning System", layout="wide")
st.title("🛡️ Systematic & Unsystematic Risk Early Warning System")

# -------- 0. ENHANCED SEARCH & RECOMMENDATIONS --------
st.sidebar.header("Search & Recommendations")

# Top 10 Recommendations + Common Tickers
top_10_suggestions = [
    "AAPL", "MSFT", "TSLA", "GOOGL", "NVDA", 
    "AMZN", "META", "TCS.NS", "RELIANCE.NS", "INFY.NS"
]

# Use a selectbox as a searchable recommendation engine
search_mode = st.sidebar.radio("Search Mode", ["Recommendations", "Custom Ticker"])

if search_mode == "Recommendations":
    selected_asset = st.sidebar.selectbox("Select from Top 10 / Popular", top_10_suggestions).upper()
else:
    selected_asset = st.sidebar.text_input("Enter any Ticker (e.g., BTC-USD, AMD)", value="AAPL").upper()

market = "^GSPC" # S&P 500 as default market benchmark

# -------- 1. CACHING DATA --------
@st.cache_data
def load_data(asset, benchmark):
    # Fetching 5 years for robust ML training
    tickers = [asset, benchmark]
    data = yf.download(tickers, start="2019-01-01")["Close"]
    return data.pct_change()

try:
    with st.spinner(f"Loading data for {selected_asset}..."):
        returns = load_data(selected_asset, market)
        pair_data = returns[[selected_asset, market]].dropna()
except Exception:
    st.error("Ticker not found or network error. Please try a valid Yahoo Finance symbol.")
    st.stop()

# -------- 2. RISK CALCULATIONS & ML FEATURE ENGINEERING --------
# Features (Lagged/Rolling for ML)
rolling_volatility = pair_data[selected_asset].rolling(window=30).std() * np.sqrt(252)
rolling_corr = pair_data[selected_asset].rolling(60).corr(pair_data[market])

# CAPM Regression
X_static = sm.add_constant(pair_data[market])
Y_static = pair_data[selected_asset]
model_static = sm.OLS(Y_static, X_static).fit()
daily_residuals = model_static.resid
beta = model_static.params.iloc[1]
r_squared = model_static.rsquared 

# Rolling OLS (3-Month Window)
rols = RollingOLS(Y_static, X_static, window=63).fit()
rolling_beta_ols = rols.params[market]
rolling_rsquared = rols.rsquared

# -------- 3. DASHBOARD METRICS --------
st.markdown(f"### 📊 Current Risk Profile: **{selected_asset}**")
m1, m2, m3 = st.columns(3)
m1.metric("Systematic Exposure (Beta)", round(beta, 2), help="Sensitivity to Market")
m2.metric("Systematic Risk (R²)", f"{round(r_squared * 100, 1)}%", help="Market Driven %")
m3.metric("Unsystematic Risk", f"{round((1 - r_squared) * 100, 1)}%", help="Company Driven %")
st.divider()

# =====================================================================
# -------- PHASES 3, 4 & 5: EARLY WARNING MODEL (ML) --------
# =====================================================================

# Target: High Volatility in the NEXT 3 Months (Top 20% Quantile)
future_vol = pair_data[selected_asset].rolling(window=63).std().shift(-63) * np.sqrt(252)
y_label = (future_vol >= future_vol.quantile(0.80)).astype(int)

# ML Data Prep
ml_df = pd.DataFrame({
    'Vol': rolling_volatility,
    'Beta': rolling_beta_ols,
    'R2': rolling_rsquared,
    'Target': y_label
}).dropna()

X_ml = ml_df[['Vol', 'Beta', 'R2']]
y_ml = ml_df['Target']

# Time-Aware Split (Last 20% is Test)
split = int(len(X_ml) * 0.8)
X_train, X_test, y_train, y_test = X_ml[:split], X_ml[split:], y_ml[:split], y_ml[split:]

# Phase 4: Logistic Regression
model_ml = LogisticRegression(class_weight='balanced').fit(X_train, y_train)
risk_prob = model_ml.predict_proba(X_ml.tail(1))[0][1]

# Prediction UI
st.subheader("🚀 3-Month Early Warning Signal")
risk_color = "red" if risk_prob > 0.5 else "green"
st.markdown(f"The probability of a **High-Risk Event** in the next 90 days is: <span style='color:{risk_color}; font-size:24px; font-weight:bold;'>{round(risk_prob * 100, 1)}%</span>", unsafe_allow_html=True)

# -------- VISUALIZATIONS --------
c1, c2 = st.columns(2)

with c1:
    st.write("#### Systematic vs Unsystematic (Rolling)")
    fig_risk, ax_r = plt.subplots(figsize=(8, 5))
    ax_r.fill_between(rolling_rsquared.index, rolling_rsquared, color='teal', alpha=0.3, label='Systematic %')
    ax_r.plot(rolling_rsquared, color='teal', lw=1)
    ax_r.set_ylabel("R-Squared")
    st.pyplot(fig_risk)

with c2:
    st.write("#### Volatility Clustering (30-Day)")
    fig_vol, ax_v = plt.subplots(figsize=(8, 5))
    ax_v.plot(rolling_volatility, color='orange')
    ax_v.axhline(rolling_volatility.mean(), color='red', linestyle='--')
    ax_v.set_ylabel("Annualized Vol")
    st.pyplot(fig_vol)

st.write("#### Idiosyncratic Shocks (Residuals)")
fig_res = plt.figure(figsize=(12, 4))
plt.bar(daily_residuals.index, daily_residuals, color='crimson', width=1)
plt.title("Company-Specific Shocks (Market Influence Removed)")
st.pyplot(fig_res)

# Phase 5: Evaluation Dashboard (Expander)
with st.expander("🔍 Model Performance Metrics (ROC & PR Curves)"):
    ec1, ec2 = st.columns(2)
    y_probs_test = model_ml.predict_proba(X_test)[:, 1]
    
    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_probs_test)
    fig_roc = plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f'AUC: {auc(fpr, tpr):.2f}')
    plt.plot([0,1],[0,1], 'k--')
    plt.title("ROC Curve")
    ec1.pyplot(fig_roc)
    
    # PR
    pre, rec, _ = precision_recall_curve(y_test, y_probs_test)
    fig_pr = plt.figure(figsize=(5, 4))
    plt.plot(rec, pre, color='purple')
    plt.title("Precision-Recall Curve")
    ec2.pyplot(fig_pr)