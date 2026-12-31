\# ⚡ Energy Demand Forecasting System



A comprehensive time-series forecasting system that predicts hourly electricity demand using multiple approaches: ARIMA, Prophet, XGBoost, and LSTM. This project demonstrates expertise in statistical modeling, machine learning, and deep learning for energy sector applications.



\## 🎯 Project Overview



This project builds and compares 4 different forecasting models to predict hourly energy consumption for the PJM electricity market. The system processes 100,000+ hourly observations, engineers 50+ features, and reaches 0.53% MAPE for one-hour-ahead forecasts on a 90-day held-out test set (3.90% for a persistence baseline).



\*\*Key Result:\*\* With leakage-free lag and rolling features, XGBoost cuts one-hour-ahead error by 86% versus a persistence baseline (0.53% vs 3.90% MAPE). ARIMA and Prophet are 90-day multi-step forecasts, a different and harder task, so they are not directly comparable.

## 📸 Project Screenshots

### Exploratory Data Analysis
<p align="center">
  <img src="screenshots/02_eda_full_timeseries_patterns.png" width="800" alt="Full Time Series"/>
  <br><em>145,392 hourly observations showing clear seasonal patterns</em>
</p>

<p align="center">
  <img src="screenshots/04_eda_hourly_demand_cycle.png" width="800" alt="Hourly Pattern"/>
  <br><em>Daily cycle with peak demand at 6-8 PM (36,500 MW) and minimum at 3-5 AM (25,700 MW)</em>
</p>

### Feature Engineering
<p align="center">
  <img src="screenshots/07_feature_eng_lag_correlation.png" width="800" alt="Lag Correlation"/>
  <br><em>Strong correlations between current demand and lag features (0.975 for lag_1)</em>
</p>

<p align="center">
  <img src="screenshots/08_feature_eng_top_features.png" width="800" alt="Top Features"/>
  <br><em>Top 20 features by correlation - rolling statistics dominate</em>
</p>

### Model Results

#### ARIMA - Statistical Baseline
<p align="center">
  <img src="screenshots/11_arima_first_week_detail.png" width="800" alt="ARIMA First Week"/>
  <br><em>ARIMA fails to capture daily cycles - MAPE: 36.74%</em>
</p>

#### Prophet - Seasonal Expert
<p align="center">
  <img src="screenshots/15_prophet_first_week_detail.png" width="800" alt="Prophet First Week"/>
  <br><em>Prophet successfully captures daily patterns - MAPE: 9.80%</em>
</p>

<p align="center">
  <img src="screenshots/12_prophet_seasonal_components.png" width="800" alt="Prophet Components"/>
  <br><em>Automatic decomposition into trend, yearly, weekly, and daily seasonality</em>
</p>

#### XGBoost - Production Champion 🏆
<p align="center">
  <img src="screenshots/18_xgboost_first_week_perfect.png" width="800" alt="XGBoost First Week"/>
  <br><em>XGBoost one-hour-ahead predictions - MAPE: 0.53%</em>
</p>

<p align="center">
  <img src="screenshots/17_xgboost_feature_importance.png" width="800" alt="Feature Importance"/>
  <br><em>Lag features dominate (figure from an earlier run; being regenerated after the leakage fix)</em>
</p>

#### LSTM - Deep Learning
<p align="center">
  <img src="screenshots/23_lstm_first_week_detail.png" width="800" alt="LSTM First Week"/>
  <br><em>LSTM sequence model - MAPE: 0.90%</em>
</p>

### Model Comparison
<p align="center">
  <img src="screenshots/25_comparison_metrics_visualization.png" width="800" alt="Metrics Comparison"/>
  <br><em>One-hour-ahead models (XGBoost, LSTM) vs 90-day multi-step models (ARIMA, Prophet)</em>
</p>

<p align="center">
  <img src="screenshots/26_comparison_first_week_all_models.png" width="800" alt="All Models"/>
  <br><em>Visual comparison shows ARIMA's failure vs ML/DL precision</em>
</p>

<p align="center">
  <img src="screenshots/24_comparison_full_report.png" width="600" alt="Full Report"/>
  <br><em>Comprehensive performance metrics and rankings</em>
</p>


\## 🚀 Models Implemented



\### 1. \*\*ARIMA (AutoRegressive Integrated Moving Average)\*\*

\- Statistical baseline model

\- Automatic parameter selection

\- Stationarity testing and differencing

\- 95% confidence intervals



\### 2. \*\*Prophet (Facebook's Time-Series Tool)\*\*

\- Multiple seasonality modeling (daily, weekly, yearly)

\- Holiday effects integration

\- Robust to missing data and outliers

\- Automatic changepoint detection



\### 3. \*\*XGBoost (Gradient Boosting)\*\*

\- 50+ engineered features (lag, rolling, temporal, cyclical)

\- Feature importance analysis

\- Early stopping and hyperparameter tuning

\- \*\*Best performer: 0.53% MAPE (one-hour-ahead)\*\*



\### 4. \*\*LSTM (Long Short-Term Memory)\*\*

\- Deep learning sequence modeling

\- 24-hour lookback window

\- Two-layer architecture with dropout

\- Learns complex temporal patterns



\## 📊 Performance Comparison



| Model | Forecast task | RMSE (MW) | MAPE (%) | R² |

|-------|---------------|-----------|----------|----|

| Persistence (1h ago) | 1h ahead | n/a | 3.90 | n/a |

| Same hour yesterday | 1h ahead | n/a | 9.09 | n/a |

| Same hour last week | 1h ahead | n/a | 12.08 | n/a |

| ARIMA | 90-day multi-step | 15,052 | 36.74 | -3.01 |

| Prophet | 90-day multi-step | 4,421 | 9.80 | 0.65 |

| \*\*XGBoost\*\* | 1h ahead | \*\*237\*\* | \*\*0.53\*\* | \*\*0.999\*\* |

| LSTM | 1h ahead | 367 | 0.90 | 0.998 |

Evaluated on the final 90 days (2,160 hours), split by time. XGBoost and LSTM use true recent values, so compare them with the persistence baselines. ARIMA and Prophet forecast the whole 90 days ahead, so compare them with each other.

\*\*Note on an earlier version:\*\* an earlier run reported 0.10% MAPE (R²=0.9999). That came from target leakage, where rolling and difference features included the current target value. The features now use only past data (`shift(1)`), which gives the figures above.



\## 🛠️ Technology Stack



| Component | Technology | Purpose |

|-----------|-----------|---------|

| \*\*Statistical Models\*\* | statsmodels, Prophet | ARIMA and seasonal forecasting |

| \*\*ML Models\*\* | XGBoost, Scikit-learn | Gradient boosting regression |

| \*\*Deep Learning\*\* | TensorFlow/Keras | LSTM neural networks |

| \*\*Data Processing\*\* | Pandas, NumPy | Data manipulation |

| \*\*Feature Engineering\*\* | Custom pipeline | Lag, rolling, temporal features |

| \*\*Visualization\*\* | Matplotlib, Seaborn, Plotly | Charts and analysis |

| \*\*Notebooks\*\* | Jupyter | Interactive development |

| \*\*Deployment\*\* | Streamlit | Dashboard (optional) |



\## 📦 Installation



\### Prerequisites

\- Python 3.9+

\- pip or conda



\### Setup



1\. \*\*Clone the repository\*\*

```bash

git clone https://github.com/yourusername/energy-demand-forecasting.git

cd energy-demand-forecasting

```



2\. \*\*Create virtual environment\*\*

```bash

python -m venv venv

venv\\Scripts\\activate  # Windows

\# source venv/bin/activate  # Mac/Linux

```



3\. \*\*Install dependencies\*\*

```bash

pip install -r requirements.txt

```



4\. \*\*Download dataset\*\*

\- PJM Hourly Energy Consumption: \[Kaggle Link](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)

\- Place `PJME\_hourly.csv` in `data/raw/`



\## 🚀 Usage



\### Run Complete Pipeline



\*\*Option 1: Jupyter Notebooks (Recommended for exploration)\*\*

```bash

jupyter notebook

```



Navigate to `notebooks/` and run in order:

1\. `01\_eda.ipynb` - Exploratory Data Analysis

2\. `02\_feature\_engineering.ipynb` - Feature creation

3\. `03\_arima.ipynb` - ARIMA model

4\. `04\_prophet.ipynb` - Prophet model

5\. `05\_xgboost.ipynb` - XGBoost model

6\. `06\_lstm.ipynb` - LSTM model

7\. `07\_model\_comparison.ipynb` - Compare all models



\*\*Option 2: Python Scripts\*\*

```bash

\# Process data

python src/data\_loader.py



\# Train models

python src/models/arima\_model.py

python src/models/prophet\_model.py

python src/models/xgboost\_model.py

python src/models/lstm\_model.py



\# Compare results

python src/evaluation.py

```



\### Quick Start with Pre-trained Models

```python

from src.models.xgboost\_model import XGBoostForecaster

import pandas as pd



\# Load model

model = XGBoostForecaster()

model.load\_model('models/xgboost\_model.pkl')



\# Load test data

test = pd.read\_csv('data/processed/test\_featured.csv')



\# Make predictions

predictions = model.predict(test)

```



\## 📁 Project Structure

```

energy-demand-forecasting/

│

├── data/

│   ├── raw/                      # Original PJM dataset

│   ├── processed/                # Cleaned data + train/test splits

│   └── predictions/              # Model outputs

│

├── notebooks/

│   ├── 01\_eda.ipynb             # Exploratory analysis

│   ├── 02\_feature\_engineering.ipynb

│   ├── 03\_arima.ipynb

│   ├── 04\_prophet.ipynb

│   ├── 05\_xgboost.ipynb

│   ├── 06\_lstm.ipynb

│   └── 07\_model\_comparison.ipynb

│

├── src/

│   ├── data\_loader.py           # Data loading and cleaning

│   ├── feature\_engineering.py    # Feature creation pipeline

│   ├── evaluation.py            # Model comparison

│   └── models/

│       ├── arima\_model.py

│       ├── prophet\_model.py

│       ├── xgboost\_model.py

│       └── lstm\_model.py

│

├── models/                       # Saved trained models

├── results/                      # Comparison reports

├── requirements.txt

└── README.md

```



\## 🔬 Key Features Engineered



\*\*Temporal Features (9):\*\*

\- Hour, day of week, day, month, year, quarter, day of year, week of year

\- Weekend indicator



\*\*Cyclical Features (8):\*\*

\- Sine/cosine encoding for hour, day of week, month, day of year



\*\*Lag Features (6):\*\*

\- Past 1, 2, 3 hours, 1 day, 2 days, 1 week



\*\*Rolling Statistics (20):\*\*

\- Moving average, std, min, max for windows: 3h, 6h, 12h, 24h, 168h



\*\*Difference Features (3):\*\*

\- 1-hour, 24-hour, and 168-hour differences



\*\*Total: 50+ features\*\*



\## 📈 Results \& Insights



\### Model Performance Summary



1\. \*\*XGBoost\*\* is the clear winner

&nbsp;  - Best MAPE: 0.53% (one-hour-ahead)

&nbsp;  - Leverages all engineered features

&nbsp;  - Fast prediction speed

&nbsp;  - Feature importance insights



2\. \*\*LSTM\*\* performs well on sequences

&nbsp;  - Good for capturing complex patterns

&nbsp;  - No feature engineering needed

&nbsp;  - Slower training time



3\. \*\*Prophet\*\* excellent for business use

&nbsp;  - Interpretable seasonality components

&nbsp;  - Easy to use

&nbsp;  - Robust to missing data



4\. \*\*ARIMA\*\* serves as solid baseline

&nbsp;  - Fast and interpretable

&nbsp;  - Good for stable patterns

&nbsp;  - Limited by linear assumptions



\### Key Learnings



\- \*\*Feature engineering is critical\*\*: the lag features are what let XGBoost cut error by 86% versus the persistence baseline

\- \*\*Seasonality matters\*\*: Daily, weekly, and yearly patterns are strong

\- \*\*Recent history is most predictive\*\*: Lag features at 1, 24, 168 hours are top-ranked

\- \*\*Ensemble potential\*\*: Combining models could yield even better results



\## 🎓 Skills Demonstrated



\- ✅ Time-series analysis and forecasting

\- ✅ Statistical modeling (ARIMA)

\- ✅ Machine learning (XGBoost)

\- ✅ Deep learning (LSTM)

\- ✅ Feature engineering for time-series

\- ✅ Model evaluation and comparison

\- ✅ Python programming

\- ✅ Data visualization

\- ✅ Production-ready code structure



\## 🔮 Future Enhancements



\- \[ ] Deploy Streamlit dashboard for real-time forecasting

\- \[ ] Implement ensemble model (combining best performers)

\- \[ ] Add weather data as external features

\- \[ ] Experiment with Transformer models

\- \[ ] Add automated retraining pipeline with MLflow

\- \[ ] Implement prediction intervals for all models

\- \[ ] Create REST API for model serving

\- \[ ] Add more sophisticated feature selection



\## 📝 License



MIT License - Feel free to use for learning and portfolio purposes



\## 👤 Author



\*\*Alzahad Nowshad\*\*

\- GitHub: \[@zahade](https://github.com/zahade)

\- LinkedIn: \[alzahad-nowshad](https://linkedin.com/in/alzahad-nowshad)

\- Email: alzahad200@gmail.com



\## 🙏 Acknowledgments



\- PJM Interconnection for the dataset

\- Kaggle for hosting the data

\- Facebook Research for Prophet

\- XGBoost and TensorFlow communities



---



\*\*⭐ If you find this project helpful, please star it on GitHub!\*\*

