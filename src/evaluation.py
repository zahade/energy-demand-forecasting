"""
Model Evaluation: Compare all forecasting models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class ModelComparator:
    """Compare multiple forecasting models."""
    
    def __init__(self):
        """Initialize comparator."""
        self.models = {}
        self.metrics = {}
        
    def add_model(self, name, predictions_df, actual_col='actual', pred_col='prediction'):
        """
        Add model predictions for comparison.
        
        Args:
            name: Model name
            predictions_df: DataFrame with predictions
            actual_col: Actual values column name
            pred_col: Predictions column name
        """
        self.models[name] = {
            'predictions': predictions_df,
            'actual_col': actual_col,
            'pred_col': pred_col
        }
        
        # Calculate metrics
        actual = predictions_df[actual_col].values
        predicted = predictions_df[pred_col].values
        
        self.metrics[name] = self.calculate_metrics(actual, predicted)
        
        print(f"✅ Added {name} model")
    
    def calculate_metrics(self, actual, predicted):
        """
        Calculate evaluation metrics.
        
        Args:
            actual: Actual values
            predicted: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        mse = mean_squared_error(actual, predicted)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actual, predicted)
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        r2 = r2_score(actual, predicted)
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'R2': r2
        }
    
    def get_metrics_table(self):
        """
        Get metrics comparison table.
        
        Returns:
            DataFrame with all metrics
        """
        metrics_df = pd.DataFrame(self.metrics).T
        metrics_df = metrics_df.round(4)
        
        # Add ranking
        metrics_df['RMSE_Rank'] = metrics_df['RMSE'].rank()
        metrics_df['MAE_Rank'] = metrics_df['MAE'].rank()
        metrics_df['MAPE_Rank'] = metrics_df['MAPE'].rank()
        metrics_df['R2_Rank'] = metrics_df['R2'].rank(ascending=False)
        
        return metrics_df
    
    def plot_metrics_comparison(self, figsize=(16, 10)):
        """Plot metrics comparison."""
        metrics_df = self.get_metrics_table()
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # RMSE
        axes[0, 0].bar(metrics_df.index, metrics_df['RMSE'], color='steelblue', alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('RMSE Comparison', fontweight='bold', fontsize=12)
        axes[0, 0].set_ylabel('RMSE (MW)')
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # MAE
        axes[0, 1].bar(metrics_df.index, metrics_df['MAE'], color='coral', alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('MAE Comparison', fontweight='bold', fontsize=12)
        axes[0, 1].set_ylabel('MAE (MW)')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # MAPE
        axes[1, 0].bar(metrics_df.index, metrics_df['MAPE'], color='lightgreen', alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('MAPE Comparison', fontweight='bold', fontsize=12)
        axes[1, 0].set_ylabel('MAPE (%)')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # R² Score
        axes[1, 1].bar(metrics_df.index, metrics_df['R2'], color='orchid', alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('R² Score Comparison', fontweight='bold', fontsize=12)
        axes[1, 1].set_ylabel('R² Score')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def plot_predictions_comparison(self, start_idx=0, end_idx=168, figsize=(16, 8)):
        """
        Plot predictions from all models.
        
        Args:
            start_idx: Start index for plotting
            end_idx: End index for plotting
            figsize: Figure size
        """
        plt.figure(figsize=figsize)
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        # Plot actual values (from first model)
        first_model = list(self.models.values())[0]
        df = first_model['predictions']
        actual_col = first_model['actual_col']
        
        if 'timestamp' in df.columns:
            x_data = df['timestamp'].iloc[start_idx:end_idx]
            plt.plot(x_data, df[actual_col].iloc[start_idx:end_idx], 
                    label='Actual', color='black', linewidth=2, alpha=0.8)
        else:
            x_data = range(start_idx, end_idx)
            plt.plot(x_data, df[actual_col].iloc[start_idx:end_idx], 
                    label='Actual', color='black', linewidth=2, alpha=0.8)
        
        # Plot predictions from each model
        for i, (name, model_data) in enumerate(self.models.items()):
            df = model_data['predictions']
            pred_col = model_data['pred_col']
            
            if 'timestamp' in df.columns:
                x_data = df['timestamp'].iloc[start_idx:end_idx]
            else:
                x_data = range(start_idx, end_idx)
            
            plt.plot(x_data, df[pred_col].iloc[start_idx:end_idx], 
                    label=name, color=colors[i % len(colors)], 
                    linewidth=1.5, alpha=0.7)
        
        plt.title('Model Predictions Comparison', fontsize=14, fontweight='bold')
        plt.xlabel('Time')
        plt.ylabel('Energy Demand (MW)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def get_best_model(self, metric='MAPE'):
        """
        Get best performing model.
        
        Args:
            metric: Metric to use for ranking
            
        Returns:
            Best model name
        """
        metrics_df = self.get_metrics_table()
        
        if metric == 'R2':
            best = metrics_df[metric].idxmax()
        else:
            best = metrics_df[metric].idxmin()
        
        return best
    
    def generate_report(self):
        """Generate comprehensive comparison report."""
        print("="*70)
        print("  ENERGY DEMAND FORECASTING - MODEL COMPARISON REPORT")
        print("="*70)
        
        metrics_df = self.get_metrics_table()
        
        print("\n📊 PERFORMANCE METRICS")
        print("-"*70)
        print(metrics_df[['RMSE', 'MAE', 'MAPE', 'R2']].to_string())
        
        print("\n🏆 RANKINGS")
        print("-"*70)
        print(metrics_df[['RMSE_Rank', 'MAE_Rank', 'MAPE_Rank', 'R2_Rank']].to_string())
        
        print("\n🥇 BEST MODELS BY METRIC")
        print("-"*70)
        print(f"Best RMSE:  {self.get_best_model('RMSE')}")
        print(f"Best MAE:   {self.get_best_model('MAE')}")
        print(f"Best MAPE:  {self.get_best_model('MAPE')}")
        print(f"Best R²:    {self.get_best_model('R2')}")
        
        print("\n💡 RECOMMENDATIONS")
        print("-"*70)
        best_overall = self.get_best_model('MAPE')
        print(f"Overall best model: {best_overall}")
        print(f"MAPE: {metrics_df.loc[best_overall, 'MAPE']:.2f}%")
        print(f"R² Score: {metrics_df.loc[best_overall, 'R2']:.4f}")
        
        print("\n" + "="*70)
    
    def save_results(self, filepath):
        """Save comparison results to CSV."""
        metrics_df = self.get_metrics_table()
        metrics_df.to_csv(filepath)
        print(f"💾 Saved comparison results: {filepath}")