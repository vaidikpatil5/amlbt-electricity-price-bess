# Causal Electricity Price Forecasting & BESS Arbitrage Optimization (AMLBT Assignment)

A zero-leakage machine learning and linear programming framework for Spanish day-ahead spot electricity price forecasting, extreme price-spike detection, and daily Battery Energy Storage System (BESS) arbitrage dispatch.

---

## Problem Overview

Wholesale electricity markets exhibit strong diurnal/weekly seasonality, regime drift, and extreme price spikes. While standard regression models optimize average error metrics (MAE/RMSE), real-world battery storage operators care about both **tail-event detection** and **economic arbitrage profit**. This project benchmarks causal rolling models across 2018 and quantifies the trade-off between statistical accuracy, spike recall, and BESS dispatch revenue.

---

## Repository Structure

```text
├── data/
│   ├── energy_dataset.csv.gz     # Spanish electricity demand, generation & prices (gzip)
│   └── weather_features.csv.gz   # Spanish 5-city hourly weather features (gzip)
├── notebooks/
│   └── amlbt_bess_forecasting.ipynb  # End-to-end Colab/Jupyter notebook
├── outputs/
│   ├── table_causal_rolling.csv      # 364-day causal rolling evaluation metrics
│   ├── fig1_pr_curve.png             # Precision-Recall curves (300 DPI)
│   ├── fig2_spike_case_study.png     # 72-hour peak spike trajectory (300 DPI)
│   └── fig3_cumulative_profit.png    # Cumulative daily BESS arbitrage profit (300 DPI)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Dataset

- **Source**: [Hourly Energy Demand, Generation, Prices, and Weather (Spain, 2015–2018)](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather)
- **Files Included (`data/`)**:
  - `energy_dataset.csv.gz` — Hourly electricity generation by source, actual/forecast load, and day-ahead/actual spot prices (35,064 hourly timestamps, 0 duplicates).
  - `weather_features.csv.gz` — Hourly meteorological measurements across 5 Spanish cities (`temp`, `wind_speed`, `humidity`), deduplicated per city-hour and averaged nationally.
- **Data Quality & Leakage Prevention**:
  - Two fully null columns (`generation hydro pumped storage aggregated` and `forecast wind offshore eday ahead`) are excluded.
  - No backward-filling (`bfill`) is used anywhere in the pipeline.
  - All realized generation, net load, price, and weather features are strictly lagged by at least 24 hours (`temp_c_lag24`, `cooling_deg_lag24`, `heating_deg_lag24`, `wind_speed_lag24`, `net_load_lag24`, etc.), yielding 23 strictly causal features across 34,803 clean hourly observations.

---

## Methodology

- **Rolling Quarterly Retraining (2018)**: Models are trained causally on all prior data and retrained at the start of each quarter (Q1–Q4 2018) to adapt to market regime shifts. Evaluation covers 364 complete 24-hour days (8,736 hours).
- **Models Benchmarked**:
  - **Causal Seasonal Naive**: Lag-168 (same hour, previous week) baseline.
  - **Causal Rolling Ridge**: Standardized linear baseline (`alpha=100.0`).
  - **Causal Rolling XGBoost (Delta)**: Predicts residual price delta over `price_lag_168` to allow tree extrapolation across price regimes, paired with an imbalanced `XGBClassifier` (`scale_pos_weight = sqrt(neg/pos)`) blended into a hybrid spike score (`0.6 * prob + 0.4 * sigmoid(z_price)` using frozen 2015–2017 training statistics).
  - **Causal Spike-Aware XGBoost**: Injects an upward dispatch premium (`+25.0 * hybrid_spike_score`) when `hybrid_spike_score >= 0.48`.
- **BESS Linear Programming Arbitrage Simulation**:
  - Solved daily via `scipy.optimize.linprog` (`highs` solver) with 10 MW max charge/discharge power, 20 MWh storage capacity, 90% one-way efficiency (81% round-trip), and zero overnight state-of-charge carry-over.
  - **Perfect Foresight Oracle Profit (364 days)**: `44,067.08 EUR`.

---

## Results (Zero-Leakage Causal Rolling Evaluation — 364 Days)

Fixed 2015–2017 95th-percentile reference spike threshold: `78.60 EUR/MWh`.

| Model | MAE | RMSE | sMAPE (%) | PR-AUC | Spike Recall | Arbitrage Profit (EUR) | % of Oracle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Causal_Seasonal_Naive` | 6.39 | 9.64 | 12.23 | 0.591 | 0.487 | 18,557.38 | 42.1% |
| `Causal_Rolling_Ridge` | 4.58 | 6.48 | 8.46 | 0.680 | 0.442 | 28,339.17 | 64.3% |
| `Causal_Rolling_XGBoost_Delta` | 4.57 | 6.50 | 8.38 | 0.797 | 0.868 | 27,898.55 | 63.3% |
| `Causal_Spike_Aware_XGBoost` | 6.65 | 9.46 | 10.70 | 0.797 | 0.868 | 16,126.66 | 36.6% |

### Key Findings

- **Spike Detection vs. Dispatch Revenue**: `Causal_Rolling_XGBoost_Delta` nearly doubles spike recall compared to Ridge (`0.868` vs. `0.442`) and lifts PR-AUC from `0.680` to `0.797`, while capturing `63.3%` of oracle battery profit.
- **Calibration Matters for LP Dispatch**: Adding a naive heuristic spike premium (`Causal_Spike_Aware_XGBoost`) degrades forecast calibration and causes suboptimal LP charge/discharge scheduling, dropping profit capture from `63.3%` to `36.6%`.

---

## Generated Figures

- `outputs/fig1_pr_curve.png` — Precision-Recall curves for causal spike detection.
- `outputs/fig2_spike_case_study.png` — 72-hour forecast trajectory around the peak 2018 price spike.
- `outputs/fig3_cumulative_profit.png` — Cumulative daily BESS arbitrage profit across 364 days.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/vaidikpatil5/amlbt-electricity-price-bess.git
cd amlbt-electricity-price-bess

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the notebook
jupyter notebook notebooks/amlbt_bess_forecasting.ipynb
```

Or open `notebooks/amlbt_bess_forecasting.ipynb` directly in Google Colab (the notebook fetches the dataset via `kagglehub`, and a local compressed copy is included in `data/`).
