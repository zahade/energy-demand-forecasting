"""
Feature Engineering: Create features for time-series forecasting
"""

import pandas as pd
import numpy as np
from typing import List


class TimeSeriesFeatureEngineer:
    """Create features for energy demand forecasting."""
    
    def __init__(self, df: pd.DataFrame, target_col: str = 'energy_mw'):
        """
        Initialize feature engineer.
        
        Args:
            df: DataFrame with timestamp and target column
            target_col: Name of target column
        """
        self.df = df.copy()
        self.target_col = target_col
        
        # Ensure timestamp is datetime
        if 'timestamp' in self.df.columns:
            self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
    
    def create_temporal_features(self):
        """Create time-based features."""
        print("📅 Creating temporal features...")
        
        self.df['hour'] = self.df['timestamp'].dt.hour
        self.df['dayofweek'] = self.df['timestamp'].dt.dayofweek
        self.df['day'] = self.df['timestamp'].dt.day
        self.df['month'] = self.df['timestamp'].dt.month
        self.df['year'] = self.df['timestamp'].dt.year
        self.df['quarter'] = self.df['timestamp'].dt.quarter
        self.df['dayofyear'] = self.df['timestamp'].dt.dayofyear
        self.df['weekofyear'] = self.df['timestamp'].dt.isocalendar().week.astype(int)
        
        # Binary indicators
        self.df['is_weekend'] = (self.df['dayofweek'] >= 5).astype(int)
        
        print(f"   ✓ Created 9 temporal features")
        
    def create_cyclical_features(self):
        """Create cyclical encoding for temporal features."""
        print("🔄 Creating cyclical features...")
        
        # Hour (24 hours)
        self.df['hour_sin'] = np.sin(2 * np.pi * self.df['hour'] / 24)
        self.df['hour_cos'] = np.cos(2 * np.pi * self.df['hour'] / 24)
        
        # Day of week (7 days)
        self.df['dayofweek_sin'] = np.sin(2 * np.pi * self.df['dayofweek'] / 7)
        self.df['dayofweek_cos'] = np.cos(2 * np.pi * self.df['dayofweek'] / 7)
        
        # Month (12 months)
        self.df['month_sin'] = np.sin(2 * np.pi * self.df['month'] / 12)
        self.df['month_cos'] = np.cos(2 * np.pi * self.df['month'] / 12)
        
        # Day of year (365 days)
        self.df['dayofyear_sin'] = np.sin(2 * np.pi * self.df['dayofyear'] / 365)
        self.df['dayofyear_cos'] = np.cos(2 * np.pi * self.df['dayofyear'] / 365)
        
        print(f"   ✓ Created 8 cyclical features")
    
    def create_lag_features(self, lags: List[int] = None):
        """
        Create lag features.
        
        Args:
            lags: List of lag periods (default: [1, 2, 3, 24, 48, 168])
        """
        if lags is None:
            # Default lags: 1, 2, 3 hours, 1 day, 2 days, 1 week
            lags = [1, 2, 3, 24, 48, 168]
        
        print(f"⏰ Creating lag features: {lags}...")
        
        for lag in lags:
            self.df[f'lag_{lag}'] = self.df[self.target_col].shift(lag)
        
        print(f"   ✓ Created {len(lags)} lag features")
    
    def create_rolling_features(self, windows: List[int] = None):
        """
        Create rolling window statistics.
        
        Args:
            windows: List of window sizes (default: [3, 6, 12, 24, 168])
        """
        if windows is None:
            # Default: 3h, 6h, 12h, 24h (1 day), 168h (1 week)
            windows = [3, 6, 12, 24, 168]
        
        print(f"📊 Creating rolling features: {windows}...")
        
        # IMPORTANT: shift(1) first, so the window only contains PAST values.
        # Without it the window includes the current hour's target (data leakage).
        past = self.df[self.target_col].shift(1)

        for window in windows:
            self.df[f'rolling_mean_{window}'] = past.rolling(window=window).mean()
            self.df[f'rolling_std_{window}'] = past.rolling(window=window).std()
            self.df[f'rolling_min_{window}'] = past.rolling(window=window).min()
            self.df[f'rolling_max_{window}'] = past.rolling(window=window).max()
        
        print(f"   ✓ Created {len(windows) * 4} rolling features")
    
    def create_diff_features(self):
        """Create difference features."""
        print("📉 Creating difference features...")
        
        # Computed on the target shifted by one hour. An unshifted diff(1) plus lag_1
        # equals the target exactly, which leaks the answer to the model.
        past = self.df[self.target_col].shift(1)

        # Change over the previous hour (known at forecast time)
        self.df['diff_1'] = past.diff(1)

        # Change vs. the same hour a day earlier, as of the previous hour
        self.df['diff_24'] = past.diff(24)

        # Change vs. the same hour a week earlier, as of the previous hour
        self.df['diff_168'] = past.diff(168)
        
        print(f"   ✓ Created 3 difference features")
    
    def create_all_features(self):
        """Create all features."""
        print("\n🔧 Creating all features...\n")
        
        self.create_temporal_features()
        self.create_cyclical_features()
        self.create_lag_features()
        self.create_rolling_features()
        self.create_diff_features()
        
        # Remove rows with NaN created by lag/rolling features
        initial_count = len(self.df)
        self.df = self.df.dropna()
        final_count = len(self.df)
        
        print(f"\n✂️ Removed {initial_count - final_count:,} rows with NaN (from lag/rolling features)")
        print(f"   Final dataset: {final_count:,} rows")
        
        return self.df
    
    def get_feature_names(self):
        """Get list of feature column names."""
        exclude_cols = ['timestamp', self.target_col]
        feature_cols = [col for col in self.df.columns if col not in exclude_cols]
        return feature_cols
    
    def save_features(self, filename: str):
        """Save featured dataset."""
        self.df.to_csv(filename, index=False)
        print(f"\n💾 Saved featured data: {filename}")