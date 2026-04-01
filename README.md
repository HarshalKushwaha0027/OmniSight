# 👁️ OmniSight: Systematic Risk & Early Warning Intelligence

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.20+-red.svg)
![scikit-learn](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange.svg)
![Statsmodels](https://img.shields.io/badge/Quant-Statsmodels-green.svg)

**OmniSight** is an advanced analytics dashboard and early-warning predictive engine. It decomposes complex system volatility into Systematic (Market-driven) and Unsystematic (Idiosyncratic) components, while utilizing machine learning to forecast future high-risk regimes.

While currently configured for financial market analysis, the underlying mathematical and predictive architecture is designed to scale across generalized system variance monitoring.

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
* **Data Pipeline:** `yfinance` (Yahoo Finance API)
* **Data Manipulation:** Pandas, NumPy
* **Quantitative Modeling:** `statsmodels` (Ordinary Least Squares & Rolling OLS)
* **Machine Learning:** `scikit-learn` (Classification, ROC, Precision-Recall)
* **Data Visualization:** Matplotlib

---

## 🚀 Installation & Usage (Local Deployment)

**1. Clone the repository**
```bash
git clone [https://github.com/HarshalKushwaha0027/OmniSight.git](https://github.com/HarshalKushwaha0027/OmniSight.git)
cd OmniSight