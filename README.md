# 🏥 Hybrid Financial Econometrics Framework
### Healthcare Stock Forecasting using GARCH · VAR · ARIMA-LSTM

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange?logo=tensorflow)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📌 Overview

A **production-grade, research-quality** pipeline that forecasts healthcare sector stock returns and volatility by integrating three complementary econometric and machine-learning paradigms:

| Component | Purpose |
|-----------|---------|
| **GARCH(1,1) / EGARCH / GJR-GARCH** | Volatility clustering & regime detection |
| **VAR** | Macroeconomic interaction & Granger causality |
| **ARIMA + LSTM (Hybrid)** | Linear trend + non-linear residual correction |

The system automatically downloads real financial data (yfinance + FRED), handles mixed-frequency alignment, and produces a fully interactive Streamlit dashboard.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    DATA LAYER                                   │
│  yfinance (XLV, UNH, JNJ, PFE, ABT, ^VIX)                     │
│  FRED API (10Y Treasury, GDP Growth, Healthcare Spending, CPI)  │
└───────────────────┬─────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                 PREPROCESSING                                   │
│  Log returns · Winsorisation · Frequency alignment              │
│  Missing-value interpolation · Outlier detection                │
└───────┬───────────────────┬───────────────────────────────────┘
        │                   │
        ▼                   ▼
┌───────────────┐   ┌───────────────────────────────────────────┐
│  GARCH Model  │   │            VAR Model                      │
│  ─────────── │   │  ─────────────────────────────────────── │
│  GARCH(1,1)  │   │  Stationarity (ADF + KPSS)               │
│  EGARCH       │   │  Automatic lag selection (AIC/BIC)        │
│  GJR-GARCH    │   │  Granger causality tests                  │
│               │   │  Impulse Response Functions               │
│  → cond_vol   │   │  FEVD                                     │
└───────┬───────┘   └───────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│              FEATURE ENGINEERING                                │
│  Lagged returns · SMA/EMA spreads · RSI · Bollinger bands      │
│  Rolling moments · Macro lags & diffs · GARCH vol · Calendar   │
└───────────────────────┬─────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│              HYBRID ARIMA + LSTM                                │
│                                                                 │
│  Step 1: Auto-ARIMA  →  linear trend forecast                  │
│  Step 2: LSTM on residuals  →  non-linear correction           │
│  Step 3: final = w_arima × ARIMA + w_lstm × LSTM               │
└───────────────────────┬─────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│                   EVALUATION                                    │
│  RMSE · MAE · MAPE · Directional Accuracy · R² · Theil U      │
│  Diebold-Mariano test · Rolling window metrics                  │
└───────────────────────┬─────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│              STREAMLIT DASHBOARD                                │
│  Live price charts · Forecast comparison · Volatility trends   │
│  Model performance table · Granger causality heatmap           │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
healthcare_forecast/
│
├── data/
│   ├── raw/                    ← Downloaded CSVs (auto-cached)
│   └── processed/              ← Clean, feature-rich DataFrames
│
├── notebooks/
│   ├── 01_eda.ipynb            ← Exploratory Data Analysis
│   ├── 02_garch_model.ipynb    ← GARCH volatility modelling
│   ├── 03_var_model.ipynb      ← VAR macroeconomic analysis
│   ├── 04_arima_lstm.ipynb     ← Hybrid model training
│   └── 05_results_analysis.ipynb ← Final evaluation
│
├── src/
│   ├── data_loader.py          ← yfinance + FRED data pipeline
│   ├── preprocessing.py        ← Cleaning, alignment, returns
│   ├── feature_engineering.py  ← Technical + macro features
│   ├── garch_model.py          ← GARCH / EGARCH / GJR-GARCH
│   ├── var_model.py            ← VAR + Granger + IRF + FEVD
│   ├── arima_model.py          ← Auto-ARIMA (pmdarima)
│   ├── lstm_model.py           ← Keras LSTM with early stopping
│   ├── hybrid_model.py         ← ARIMA + LSTM orchestrator
│   ├── evaluation.py           ← Metrics + Diebold-Mariano
│   ├── visualization.py        ← All matplotlib plots
│   └── utils.py                ← Config, logging, helpers
│
├── models/
│   └── saved_models/           ← Pickled & Keras saved models
│
├── outputs/
│   ├── plots/                  ← All generated PNG figures
│   └── metrics/                ← CSV metric reports
│
├── config/
│   └── config.yaml             ← All hyperparameters & paths
│
├── app/
│   └── dashboard.py            ← Streamlit interactive app
│
├── main.py                     ← Master pipeline entry point
├── requirements.txt
├── LICENSE
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourname/healthcare-forecast.git
cd healthcare-forecast

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. (Optional) Configure FRED API Key

```bash
export FRED_API_KEY="your_key_here"
# Get a free key at: https://fred.stlouisfed.org/docs/api/api_key.html
# Without a key, synthetic macro data is used automatically
```

### 3. Run the Full Pipeline

```bash
python main.py
```

**Optional flags:**

```bash
python main.py --skip-var          # Skip VAR modelling (faster)
python main.py --skip-lstm         # ARIMA only (no LSTM)
python main.py --no-plots          # Skip plot generation
python main.py --config config/config.yaml  # Custom config path
```

### 4. Launch the Dashboard

```bash
streamlit run app/dashboard.py
```

Open `http://localhost:8501` in your browser.

### 5. Explore Notebooks

```bash
jupyter notebook notebooks/
```

Run notebooks in order: `01_eda` → `02_garch` → `03_var` → `04_arima_lstm` → `05_results`

---

## ⚙️ Configuration

All settings live in `config/config.yaml`. Key parameters:

```yaml
data:
  tickers: [XLV, UNH, JNJ, PFE, ABT]
  start_date: "2015-01-01"
  target_ticker: "XLV"

garch:
  model_type: "GARCH"     # GARCH | EGARCH | GJR-GARCH
  p: 1
  q: 1

arima:
  max_p: 5
  max_q: 5
  stepwise: true

lstm:
  units: [128, 64]
  dropout: 0.2
  epochs: 100
  sequence_length: 60

hybrid:
  weight_arima: 0.6
  weight_lstm: 0.4
```

---

## 📊 Model Details

### GARCH Volatility Model
- Fits GARCH(1,1), EGARCH, and GJR-GARCH variants
- Selects best model by AIC/BIC
- Generates 22-day forward volatility forecast
- Conditional volatility used as LSTM input feature

### VAR Model
- ADF + KPSS stationarity tests with automatic differencing
- Automatic lag selection via AIC/BIC/HQIC
- Pairwise Granger causality matrix
- 20-period Impulse Response Functions
- Forecast Error Variance Decomposition

### Hybrid ARIMA-LSTM
- **Stage 1**: `auto_arima` selects optimal (p,d,q) order
- **Stage 2**: Multi-layer LSTM (128 → 64 units) trained on ARIMA residuals
  - Inputs: lagged residuals + macro variables + GARCH conditional volatility
  - Dropout regularisation + EarlyStopping + ReduceLROnPlateau
  - Rolling-window evaluation to prevent data leakage
- **Stage 3**: Weighted combination: `0.6 × ARIMA + 0.4 × LSTM`

---

## 📈 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| RMSE | Root Mean Squared Error |
| MAE | Mean Absolute Error |
| MAPE | Mean Absolute Percentage Error |
| DA | Directional Accuracy (% correct signs) |
| R² | Coefficient of Determination |
| Theil U | Theil's U statistic vs. naïve random walk |
| DM Test | Diebold-Mariano equal predictive accuracy test |

---

## 📸 Dashboard Screenshots

> After running `main.py`, launch the dashboard with `streamlit run app/dashboard.py`

| Tab | Description |
|-----|-------------|
| **Overview** | Live price chart, return distribution, Q-Q plot |
| **Forecasts** | ARIMA / LSTM / Hybrid vs Actual comparison |
| **Volatility** | GARCH conditional volatility + forward forecast |
| **Model Comparison** | Metric table + bar chart comparison |
| **Macroeconomics** | Macro time series + Granger causality matrix |

---

## 🔬 Research Context

This framework is inspired by:
- Engle (1982) — ARCH models for time-varying volatility
- Sims (1980) — Vector Autoregressions
- Box & Jenkins (1976) — ARIMA methodology
- Hochreiter & Schmidhuber (1997) — Long Short-Term Memory networks
- Zhang (2003) — Hybrid ARIMA-ANN forecasting

---

## 🛠️ Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| yfinance | 0.2.40 | Stock price download |
| fredapi | 0.5.2 | Macro data (FRED) |
| arch | 7.0.0 | GARCH models |
| pmdarima | 2.0.4 | Auto-ARIMA |
| statsmodels | 0.14.2 | VAR model |
| tensorflow | 2.16.1 | LSTM neural network |
| scikit-learn | 1.5.0 | Preprocessing & metrics |
| streamlit | 1.35.0 | Interactive dashboard |
| plotly | 5.22.0 | Interactive charts |
| matplotlib | 3.9.0 | Static plots |

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit changes: `git commit -m 'Add some feature'`
4. Push to branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

*Built with ❤️ for financial econometrics research and production forecasting.*
