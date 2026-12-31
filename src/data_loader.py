"""
Data Loader: Load and prepare energy consumption data
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class EnergyDataLoader:
    """Load and prepare PJM energy consumption data."""
    
    def __init__(self, file_path: str):
        """
        Initialize data loader.
        
        Args:
            file_path: Path to CSV file
        """
        self.file_path = file_path
        self.df = None
        self.train = None
        self.test = None
        
    def load_data(self):
        """Load data from CSV file."""
        print(f"📁 Loading data from: {self.file_path}")
        
        try:
            # Load CSV
            self.df = pd.read_csv(self.file_path)
            
            # Get column names
            cols = self.df.columns.tolist()
            print(f"   Columns found: {cols}")
            
            # Rename columns for consistency
            # PJM dataset has 'Datetime' and 'PJME_MW' (or similar)
            if 'Datetime' in cols:
                self.df.rename(columns={'Datetime': 'timestamp'}, inplace=True)
            
            # Rename energy column to standard name
            energy_col = [c for c in cols if c != 'Datetime' and c != 'timestamp'][0]
            self.df.rename(columns={energy_col: 'energy_mw'}, inplace=True)
            
            # Convert to datetime
            self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
            
            # Sort by timestamp
            self.df = self.df.sort_values('timestamp').reset_index(drop=True)
            
            # Remove any duplicates
            self.df = self.df.drop_duplicates(subset=['timestamp'])
            
            print(f"✅ Loaded {len(self.df):,} records")
            print(f"   Date range: {self.df['timestamp'].min()} to {self.df['timestamp'].max()}")
            print(f"   Duration: {(self.df['timestamp'].max() - self.df['timestamp'].min()).days} days")
            
            return self.df
            
        except Exception as e:
            print(f"❌ Error loading data: {str(e)}")
            raise
    
    def check_data_quality(self):
        """Check for data quality issues."""
        print("\n🔍 Data Quality Check:")
        
        # Missing values
        missing = self.df['energy_mw'].isna().sum()
        missing_pct = (missing / len(self.df)) * 100
        print(f"   Missing values: {missing:,} ({missing_pct:.2f}%)")
        
        # Negative values
        negative = (self.df['energy_mw'] < 0).sum()
        print(f"   Negative values: {negative:,}")
        
        # Zero values
        zeros = (self.df['energy_mw'] == 0).sum()
        print(f"   Zero values: {zeros:,}")
        
        # Check time gaps
        time_diff = self.df['timestamp'].diff()   # local variable: keep it out of the dataframe
        expected_freq = pd.Timedelta(hours=1)
        gaps = (time_diff != expected_freq).sum()
        print(f"   Time gaps (non-hourly): {gaps:,}")
        
        # Statistics
        print(f"\n📊 Basic Statistics:")
        print(f"   Mean: {self.df['energy_mw'].mean():.2f} MW")
        print(f"   Median: {self.df['energy_mw'].median():.2f} MW")
        print(f"   Min: {self.df['energy_mw'].min():.2f} MW")
        print(f"   Max: {self.df['energy_mw'].max():.2f} MW")
        print(f"   Std Dev: {self.df['energy_mw'].std():.2f} MW")
        
    def clean_data(self):
        """Clean data issues."""
        print("\n🧹 Cleaning data...")
        
        initial_count = len(self.df)
        
        # Handle missing values - forward fill
        if self.df['energy_mw'].isna().sum() > 0:
            self.df['energy_mw'] = self.df['energy_mw'].fillna(method='ffill')
            self.df['energy_mw'] = self.df['energy_mw'].fillna(method='bfill')
            print(f"   ✓ Filled missing values")
        
        # Remove negative values (invalid for energy consumption)
        if (self.df['energy_mw'] < 0).sum() > 0:
            self.df = self.df[self.df['energy_mw'] >= 0]
            print(f"   ✓ Removed negative values")
        
        # Fill time gaps with NaN then interpolate
        self.df = self.df.set_index('timestamp')
        self.df = self.df.resample('H').mean()  # Ensure hourly frequency
        self.df['energy_mw'] = self.df['energy_mw'].interpolate(method='linear')
        self.df = self.df.reset_index()
        
        final_count = len(self.df)
        print(f"   Final records: {final_count:,} (changed: {final_count - initial_count:+,})")
        
    def train_test_split(self, test_size_days=90):
        """
        Split data into train and test sets.
        
        Args:
            test_size_days: Number of days for test set (default 90 days)
        """
        print(f"\n✂️ Splitting data (test size: {test_size_days} days)...")
        
        # Calculate split point
        split_date = self.df['timestamp'].max() - pd.Timedelta(days=test_size_days)
        
        self.train = self.df[self.df['timestamp'] <= split_date].copy()
        self.test = self.df[self.df['timestamp'] > split_date].copy()
        
        print(f"   Train: {len(self.train):,} records ({self.train['timestamp'].min()} to {self.train['timestamp'].max()})")
        print(f"   Test:  {len(self.test):,} records ({self.test['timestamp'].min()} to {self.test['timestamp'].max()})")
        
        return self.train, self.test
    
    def save_processed_data(self):
        """Save processed data into <repo>/data/processed (created if missing)."""
        print("\n💾 Saving processed data...")

        # Always resolve from the repo root, so it works from any notebook folder
        out_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save full dataset
        self.df.to_csv(out_dir / "energy_data_clean.csv", index=False)
        print(f"   ✓ Saved: {out_dir / 'energy_data_clean.csv'}")

        # Save train/test splits
        if self.train is not None and self.test is not None:
            self.train.to_csv(out_dir / "train.csv", index=False)
            self.test.to_csv(out_dir / "test.csv", index=False)
            print(f"   ✓ Saved: {out_dir / 'train.csv'}")
            print(f"   ✓ Saved: {out_dir / 'test.csv'}")

    def get_summary(self):
        """Get dataset summary."""
        summary = {
            'total_records': len(self.df),
            'start_date': self.df['timestamp'].min(),
            'end_date': self.df['timestamp'].max(),
            'duration_days': (self.df['timestamp'].max() - self.df['timestamp'].min()).days,
            'mean_mw': self.df['energy_mw'].mean(),
            'median_mw': self.df['energy_mw'].median(),
            'min_mw': self.df['energy_mw'].min(),
            'max_mw': self.df['energy_mw'].max(),
            'std_mw': self.df['energy_mw'].std(),
        }
        return summary