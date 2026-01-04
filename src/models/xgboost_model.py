"""
XGBoost Model: Gradient boosting for time-series forecasting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle


class XGBoostForecaster:
    """XGBoost model for energy demand forecasting."""
    
    def __init__(self, **xgb_params):
        """
        Initialize XGBoost forecaster.
        
        Args:
            **xgb_params: XGBoost parameters
        """
        # Default parameters
        default_params = {
            'objective': 'reg:squarederror',
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
        }
        
        # Update with user params
        default_params.update(xgb_params)
        
        self.model = xgb.XGBRegressor(**default_params)
        self.feature_names = None
        self.fitted = False
        
    def prepare_features(self, df, target_col='energy_mw', drop_cols=None):
        """
        Prepare features and target.
        
        Args:
            df: DataFrame with features
            target_col: Target column name
            drop_cols: Additional columns to drop
            
        Returns:
            X (features), y (target)
        """
        if drop_cols is None:
            drop_cols = []
        
        # Columns to exclude from features
        exclude = ['timestamp', target_col] + drop_cols
        
        # Get feature columns
        feature_cols = [col for col in df.columns if col not in exclude]
        
        X = df[feature_cols]
        y = df[target_col] if target_col in df.columns else None
        
        self.feature_names = feature_cols
        
        return X, y
    
    def fit(self, train_df, target_col='energy_mw', drop_cols=None, 
            eval_set=None, verbose=True):
        """
        Fit XGBoost model.
        
        Args:
            train_df: Training DataFrame with features
            target_col: Target column name
            drop_cols: Columns to drop
            eval_set: Validation set for early stopping
            verbose: Print training progress
        """
        print("🚀 Training XGBoost model...")
        
        # Prepare features
        X_train, y_train = self.prepare_features(train_df, target_col, drop_cols)
        
        print(f"   Training samples: {len(X_train):,}")
        print(f"   Features: {len(self.feature_names)}")
        
        # Fit model
        if eval_set is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=verbose
            )
        else:
            self.model.fit(X_train, y_train, verbose=verbose)
        
        self.fitted = True
        
        print("   ✅ Model trained successfully")
        
        return self.model
    
    def predict(self, test_df, target_col='energy_mw', drop_cols=None):
        """
        Make predictions.
        
        Args:
            test_df: Test DataFrame with features
            target_col: Target column name (for exclusion)
            drop_cols: Columns to drop
            
        Returns:
            Predictions array
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        X_test, _ = self.prepare_features(test_df, target_col, drop_cols)
        
        predictions = self.model.predict(X_test)
        
        return predictions
    
    def get_feature_importance(self, importance_type='weight', top_n=20):
        """
        Get feature importance.
        
        Args:
            importance_type: 'weight', 'gain', or 'cover'
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
        
        # Get importance
        importance = self.model.get_booster().get_score(importance_type=importance_type)
        
        # Convert to dataframe
        importance_df = pd.DataFrame({
            'feature': list(importance.keys()),
            'importance': list(importance.values())
        })
        
        # Sort by importance
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        # Get top N
        if top_n:
            importance_df = importance_df.head(top_n)
        
        return importance_df
    
    def plot_feature_importance(self, importance_type='weight', top_n=20, figsize=(12, 8)):
        """
        Plot feature importance.
        
        Args:
            importance_type: 'weight', 'gain', or 'cover'
            top_n: Number of top features to show
            figsize: Figure size
        """
        importance_df = self.get_feature_importance(importance_type, top_n)
        
        plt.figure(figsize=figsize)
        plt.barh(range(len(importance_df)), importance_df['importance'].values)
        plt.yticks(range(len(importance_df)), importance_df['feature'].values)
        plt.xlabel(f'Importance ({importance_type})')
        plt.title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.show()
    
    def plot_learning_curve(self, results):
        """
        Plot learning curve from evaluation results.
        
        Args:
            results: Evaluation results from fit with eval_set
        """
        if 'validation_0' not in results:
            print("No validation results to plot")
            return
        
        epochs = len(results['validation_0']['rmse'])
        x_axis = range(0, epochs)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(x_axis, results['validation_0']['rmse'], label='Train')
        if 'validation_1' in results:
            ax.plot(x_axis, results['validation_1']['rmse'], label='Validation')
        
        ax.legend()
        ax.set_ylabel('RMSE')
        ax.set_xlabel('Iteration')
        ax.set_title('XGBoost Learning Curve', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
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
        return self.model.get_params()