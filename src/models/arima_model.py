"""
ARIMA Model: Statistical time-series forecasting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import pickle
import warnings
warnings.filterwarnings('ignore')


class ARIMAForecaster:
    """ARIMA model for energy demand forecasting."""
    
    def __init__(self, order=(1, 1, 1)):
        """
        Initialize ARIMA forecaster.
        
        Args:
            order: ARIMA order (p, d, q)
        """
        self.order = order
        self.model = None
        self.fitted_model = None
        self.train_data = None
        
    def check_stationarity(self, data, name="Series"):
        """
        Check if series is stationary using ADF test.
        
        Args:
            data: Time series data
            name: Name for display
        """
        print(f"\n🔍 Stationarity Test: {name}")
        
        result = adfuller(data.dropna())
        
        print(f"   ADF Statistic: {result[0]:.6f}")
        print(f"   p-value: {result[1]:.6f}")
        print(f"   Critical Values:")
        for key, value in result[4].items():
            print(f"      {key}: {value:.3f}")
        
        if result[1] <= 0.05:
            print(f"   ✅ Stationary (p-value ≤ 0.05)")
            return True
        else:
            print(f"   ❌ Non-stationary (p-value > 0.05)")
            return False
    
    def find_optimal_order(self, data, max_p=5, max_d=2, max_q=5):
        """
        Find optimal ARIMA order using AIC.
        
        Args:
            data: Training data
            max_p: Maximum p to try
            max_d: Maximum d to try
            max_q: Maximum q to try
            
        Returns:
            Best order (p, d, q)
        """
        print(f"\n🔍 Finding optimal ARIMA order...")
        print(f"   Testing combinations: p=[0-{max_p}], d=[0-{max_d}], q=[0-{max_q}]")
        
        best_aic = np.inf
        best_order = None
        
        # Try different combinations
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        model = ARIMA(data, order=(p, d, q))
                        fitted = model.fit()
                        
                        if fitted.aic < best_aic:
                            best_aic = fitted.aic
                            best_order = (p, d, q)
                    except:
                        continue
        
        print(f"\n   ✅ Best order: {best_order} (AIC: {best_aic:.2f})")
        return best_order
    
    def fit(self, train_data):
        """
        Fit ARIMA model.
        
        Args:
            train_data: Training time series (pandas Series or array)
        """
        print(f"\n🚀 Fitting ARIMA{self.order}...")
        
        self.train_data = train_data
        
        # Create and fit model
        self.model = ARIMA(train_data, order=self.order)
        self.fitted_model = self.model.fit()
        
        print(f"   ✅ Model fitted successfully")
        print(f"\n   Model Summary:")
        print(f"   AIC: {self.fitted_model.aic:.2f}")
        print(f"   BIC: {self.fitted_model.bic:.2f}")
        print(f"   Log Likelihood: {self.fitted_model.llf:.2f}")
        
        return self.fitted_model
    
    def predict(self, steps=1):
        """
        Make predictions.
        
        Args:
            steps: Number of steps to forecast
            
        Returns:
            Predictions array
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before prediction")
        
        forecast = self.fitted_model.forecast(steps=steps)
        return forecast
    
    def predict_with_intervals(self, steps=1, alpha=0.05):
        """
        Make predictions with confidence intervals.
        
        Args:
            steps: Number of steps to forecast
            alpha: Significance level (default 0.05 for 95% CI)
            
        Returns:
            DataFrame with predictions and intervals
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before prediction")
        
        forecast_result = self.fitted_model.get_forecast(steps=steps)
        
        predictions = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int(alpha=alpha)
        
        result_df = pd.DataFrame({
            'prediction': predictions,
            'lower_bound': conf_int.iloc[:, 0],
            'upper_bound': conf_int.iloc[:, 1]
        })
        
        return result_df
    
    def plot_diagnostics(self):
        """Plot model diagnostics."""
        if self.fitted_model is None:
            raise ValueError("Model must be fitted first")
        
        print("\n📊 Generating diagnostic plots...")
        
        fig = self.fitted_model.plot_diagnostics(figsize=(16, 10))
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filepath):
        """Save fitted model."""
        if self.fitted_model is None:
            raise ValueError("No fitted model to save")
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.fitted_model, f)
        
        print(f"💾 Model saved: {filepath}")
    
    def load_model(self, filepath):
        """Load fitted model."""
        with open(filepath, 'rb') as f:
            self.fitted_model = pickle.load(f)
        
        print(f"📁 Model loaded: {filepath}")
        
    def get_model_summary(self):
        """Get model summary as string."""
        if self.fitted_model is None:
            return "Model not fitted yet"
        
        return str(self.fitted_model.summary())