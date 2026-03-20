# XGBoost Weather Forecaster: High-Performance Gradient Boosting

A state-of-the-art machine learning solution for hourly temperature forecasting using **XGBoost (Extreme Gradient Boosting)**. This project demonstrates how specialized feature engineering can transform standard weather data into a powerful predictive engine that rivals complex neural networks.

## Project Overview

While Deep Learning excels in many areas, Gradient Boosting Decision Trees (GBDT) are often the gold standard for tabular time-series data. This repository implements an optimized XGBoost regressor that achieves high accuracy with significantly lower computational overhead than deep learning models.

**Key Features:**
- **Automated Data Pipeline:** Integrated cleaning for categorical data and precise hourly resampling.
- **Expert Feature Engineering:** 
  - **Lag Features:** 1-24 hour lookback windows to capture temporal momentum.
  - **Rolling Statistics:** 24-hour moving averages and standard deviations for volatility analysis.
  - **Temporal cyclical encoding:** To model daily and annual seasonality.
- **Precision Training:** Hyperparameter-tuned regression with early stopping based on `RMSE`.
- **Full Interpretability:** Built-in feature importance analysis to understand "why" the model makes its predictions.

## Repository Structure

- `XGboost.ipynb`: The main research and training sandbox.
- `weatherHistory.csv`: (Required) Dataset file.
- `xgboost_model/`: Storage for the serialized model and its corresponding scaler.

## Getting Started

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn xgboost scikit-learn joblib
```

### Usage

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/IyadKouloughli/weather-xgboost-predictor
    cd weather-xgboost-predictor
    ```

2.  **Dataset Preparation:**
    Ensure your `weatherHistory.csv` is in the project root.

3.  **Run the Analysis:**
    Launch the Jupyter environment:
    ```bash
    jupyter notebook XGboost.ipynb
    ```

## Methodology

The project follows a standard machine learning lifecycle:
1.  **Normalization:** Data is standardized using `StandardScaler` to ensure stability.
2.  **Supervised Conversion:** Time-series data is converted into a supervised learning set where $t-24...t-1$ predicts $t$.
3.  **Optimization:** A validation subset (15%) is used to pinpoint the optimal boosting round, preventing overfitting.
4.  **Forecast:** Final evaluation on a 15% holdout test set to ensure world-ready performance.

## Results & Insights

The results go beyond raw numbers. This project visualizes:
- **Actual vs. Predicted:** Clear time-series alignment plots.
- **Feature Importance:** Dynamic bar charts showing which features (e.g., Humidity, Pressure, or specific Lags) are the strongest predictors.