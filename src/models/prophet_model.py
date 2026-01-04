"""
Prophet Model: Facebook's time-series forecasting tool
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
import pickle
import warnings
warnings.filterwarnings('ignore')


class ProphetForecaster:
    """Prophet model for energy demand forecasting."""
    
    def __init__(self, 
                 seasonality_mode='multiplicative',
                 yearly_seasonality=True,
                 weekly_seasonality=True,
                 daily_seasonality=True):
        """
        Initialize Prophet forecaster.
        
        Args:
            seasonality_mode: 'additive' or 'multiplicative'
            yearly_seasonality: Enable yearly seasonality
            weekly_seasonality: Enable weekly seasonality
            daily_seasonality: Enable daily seasonality
        """
        self.model = Prophet(
            seasonality_mode=seasonality_mode,
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            daily_seasonality=daily_seasonality,
        )
        
        self.fitted = False
        self.train_data = None
        
    def prepare_data(self, df, timestamp_col='timestamp', target_col='energy_mw'):
        """
        Prepare data for Prophet (requires 'ds' and 'y' columns).
        
        Args:
            df: DataFrame with timestamp and target
            timestamp_col: Name of timestamp column
            target_col: Name of target column
            
        Returns:
            DataFrame with 'ds' and 'y' columns
        """
        prophet_df = pd.DataFrame({
            'ds': pd.to_datetime(df[timestamp_col]),
            'y': df[target_col]
        })
        
        return prophet_df
    
    def fit(self, train_df, timestamp_col='timestamp', target_col='energy_mw'):
        """
        Fit Prophet model.
        
        Args:
            train_df: Training DataFrame
            timestamp_col: Name of timestamp column
            target_col: Name of target column
        """
        print("🚀 Fitting Prophet model...")
        
        # Prepare data
        self.train_data = self.prepare_data(train_df, timestamp_col, target_col)
        
        # Fit model
        self.model.fit(self.train_data)
        self.fitted = True
        
        print("   ✅ Model fitted successfully")
        
        return self.model
    
    def predict(self, periods=1, freq='H'):
        """
        Make future predictions.
        
        Args:
            periods: Number of periods to forecast
            freq: Frequency ('H' for hourly, 'D' for daily)
            
        Returns:
            DataFrame with predictions
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        
        # Make predictions
        forecast = self.model.predict(future)
        
        return forecast
    
    def predict_test_period(self, test_df, timestamp_col='timestamp'):
        """
        Make predictions for test period.
        
        Args:
            test_df: Test DataFrame with timestamps
            timestamp_col: Name of timestamp column
            
        Returns:
            DataFrame with predictions
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Create dataframe with test timestamps
        future = pd.DataFrame({
            'ds': pd.to_datetime(test_df[timestamp_col])
        })
        
        # Predict
        forecast = self.model.predict(future)
        
        return forecast
    
    def plot_forecast(self, forecast, figsize=(16, 8)):
        """
        Plot forecast with Prophet's built-in plotting.
        
        Args:
            forecast: Forecast DataFrame from predict()
            figsize: Figure size
        """
        fig = self.model.plot(forecast, figsize=figsize)
        plt.title('Prophet Forecast', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('Energy Demand (MW)')
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_components(self, forecast, figsize=(16, 12)):
        """
        Plot forecast components (trend, seasonality).
        
        Args:
            forecast: Forecast DataFrame from predict()
            figsize: Figure size
        """
        fig = self.model.plot_components(forecast, figsize=figsize)
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_predictions_vs_actual(self, test_df, forecast, 
                                   timestamp_col='timestamp', 
                                   target_col='energy_mw',
                                   figsize=(16, 6)):
        """
        Plot predictions vs actual values.
        
        Args:
            test_df: Test DataFrame with actual values
            forecast: Forecast DataFrame
            timestamp_col: Timestamp column name
            target_col: Target column name
            figsize: Figure size
        """
        plt.figure(figsize=figsize)
        
        # Plot actual
        plt.plot(test_df[timestamp_col], test_df[target_col], 
                label='Actual', color='blue', alpha=0.7, linewidth=1.5)
        
        # Plot predictions
        plt.plot(forecast['ds'], forecast['yhat'], 
                label='Prophet Forecast', color='red', alpha=0.7, linewidth=1.5)
        
        # Plot confidence intervals
        plt.fill_between(forecast['ds'], 
                        forecast['yhat_lower'], 
                        forecast['yhat_upper'], 
                        alpha=0.2, color='red', label='95% Confidence Interval')
        
        plt.title('Prophet Model: Predictions vs Actual', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('Energy Demand (MW)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def add_country_holidays(self, country_name='US'):
        """
        Add country holidays to model.
        
        Args:
            country_name: Country code (e.g., 'US', 'UK', 'IN')
        """
        self.model.add_country_holidays(country_name=country_name)
        print(f"   ✓ Added {country_name} holidays")
    
    def add_custom_seasonality(self, name, period, fourier_order):
        """
        Add custom seasonality.
        
        Args:
            name: Name of seasonality
            period: Period in days
            fourier_order: Number of Fourier components
        """
        self.model.add_seasonality(
            name=name,
            period=period,
            fourier_order=fourier_order
        )
        print(f"   ✓ Added custom seasonality: {name} (period={period}, order={fourier_order})")
    
    def save_model(self, filepath):
        """Save fitted model."""
        if not self.fitted:
            raise ValueError("No fitted model to save")
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        
        print(f"💾 Model saved: {filepath}")
    
    def load_model(self, filepath):
        """Load fitted model."""
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        
        self.fitted = True
        print(f"📁 Model loaded: {filepath}")
    
    def get_model_params(self):
        """Get model parameters."""
        if not self.fitted:
            return "Model not fitted yet"
        
        params = {
            'seasonality_mode': self.model.seasonality_mode,
            'yearly_seasonality': self.model.yearly_seasonality,
            'weekly_seasonality': self.model.weekly_seasonality,
            'daily_seasonality': self.model.daily_seasonality,
        }
        
        return params