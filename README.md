# 👁️ OmniSight: Systematic Risk & Early Warning Intelligence

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.20+-red.svg)
![scikit-learn](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange.svg)
![Statsmodels](https://img.shields.io/badge/Quant-Statsmodels-green.svg)

### 🚀 **Live Demo: [Try OmniSight Here]([https://omnisight-risk-analyzer.streamlit.app/])**

**OmniSight** is an advanced analytics dashboard and early-warning predictive engine. It decomposes complex system volatility into Systematic (Market-driven) and Unsystematic (Idiosyncratic) components, while utilizing machine learning to forecast future high-risk regimes. 

While currently configured for financial market analysis, the underlying mathematical and predictive architecture is designed to scale across generalized system variance monitoring.

---

## 📸 System Dashboard

*(Note: Click to expand images)*

### 1. OmniSight Command Center & Risk Metrics
> Real-time systematic vs. unsystematic risk decomposition using CAPM.
![Command Center](figures/dashboard.png)

### 2. Early Warning Machine Learning Engine
> Logistic Regression probability forecasting for top-20% high-risk events over a 3-month horizon.
![ML Predictions](figures/ml_prediction.png)

### 3. Dynamic Regime Tracking & Residual Shocks
> 63-day Rolling OLS and isolated idiosyncratic daily shocks.
![Rolling Risk](figures/rolling_risk.png)

---

## ✨ Core Capabilities

* **🔍 Dynamic Asset Search**: Instantly pull historical data for global assets via the Yahoo Finance API, featuring an integrated recommendation engine.
* **📉 Variance Decomposition (CAPM)**: Automatically splits total system risk into Systematic Exposure ($R^2$) and Unsystematic Specific Risk ($1 - R^2$).
* **🌊 Dynamic Regime Tracking**: Utilizes a 63-day **Rolling OLS Regression** to capture shifting market exposure and volatility clustering in real-time.
* **🚨 ML Early Warning System**: Deploys a balanced **Logistic Regression** model, trained on lagged rolling features, to predict the probability of a top-20% high-volatility event occurring in the next 3 months.
* **📊 Residual Shock Isolation**: Extracts and visualizes daily regression residuals ($\epsilon$) to pinpoint exact moments where specific internal events overpowered broader market trends.
* **📈 Real-Time Model Evaluation**: Generates live ROC-AUC and Precision-Recall curves to validate the predictive engine's performance on unseen test data.

---

## 🛠️ Tech Stack Architecture

* **Frontend UI:** Streamlit
* **Data Pipeline:** `yfinance`
* **Data Manipulation:** Pandas, NumPy
* **Quantitative Modeling:** `statsmodels` (Ordinary Least Squares & Rolling OLS)
* **Machine Learning:** `scikit-learn` (Classification, ROC, Precision-Recall)

---

## 🧠 Methodological Framework

### 1. Risk Isolation (Variance Decomposition)
Utilizing a linear regression framework, OmniSight mathematically isolates the variance of the residuals ($Var(\epsilon)$) to prove exactly how much of a system's movement is completely detached from the baseline index:
$$R_i - R_f = \alpha + \beta (R_m - R_f) + \epsilon$$

### 2. Time-Aware Predictive Modeling
To strictly prevent data leakage, the early-warning model utilizes a **sequential, time-aware train-test split**. Because severe shocks (high-risk events) are statistically rare, the target variable defines high risk as the top 20% quantile of 3-month forward volatility. The model architecture utilizes `class_weight='balanced'` to heavily penalize missed detections of these critical outlier events.

---

## 🚀 Installation & Usage (Local Deployment)

**1. Clone the repository**
```bash
git clone [https://github.com/HarshalKushwaha0027/OmniSight.git](https://github.com/HarshalKushwaha0027/OmniSight.git)
cd OmniSight