"""
LSTM Model: Deep learning for time-series forecasting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import MinMaxScaler
import pickle
import warnings
warnings.filterwarnings('ignore')


class LSTMForecaster:
    """LSTM model for energy demand forecasting."""
    
    def __init__(self, 
                 sequence_length=24,
                 lstm_units=64,
                 dropout=0.2,
                 learning_rate=0.001):
        """
        Initialize LSTM forecaster.
        
        Args:
            sequence_length: Number of time steps to look back
            lstm_units: Number of LSTM units per layer
            dropout: Dropout rate for regularization
            learning_rate: Learning rate for optimizer
        """
        self.sequence_length = sequence_length
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.history = None
        self.fitted = False
        
    def create_sequences(self, data, target_col_idx=0):
        """
        Create sequences for LSTM input.
        
        Args:
            data: Scaled data array
            target_col_idx: Index of target column
            
        Returns:
            X (sequences), y (targets)
        """
        X, y = [], []
        
        for i in range(self.sequence_length, len(data)):
            X.append(data[i - self.sequence_length:i])
            y.append(data[i, target_col_idx])
        
        return np.array(X), np.array(y)
    
    def build_model(self, n_features):
        """
        Build LSTM model architecture.
        
        Args:
            n_features: Number of input features
        """
        print("🏗️ Building LSTM model...")
        
        model = keras.Sequential([
            # First LSTM layer with return sequences
            layers.LSTM(
                self.lstm_units,
                return_sequences=True,
                input_shape=(self.sequence_length, n_features)
            ),
            layers.Dropout(self.dropout),
            
            # Second LSTM layer
            layers.LSTM(self.lstm_units, return_sequences=False),
            layers.Dropout(self.dropout),
            
            # Dense layers
            layers.Dense(32, activation='relu'),
            layers.Dropout(self.dropout),
            
            # Output layer
            layers.Dense(1)
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        self.model = model
        
        print("   ✅ Model architecture created")
        print(f"\n{model.summary()}")
        
        return model
    
    def prepare_data(self, df, feature_cols=None, target_col='energy_mw'):
        """
        Prepare and scale data for LSTM.
        
        Args:
            df: DataFrame with features
            feature_cols: List of feature columns (if None, use all except timestamp and target)
            target_col: Target column name
            
        Returns:
            Scaled data, feature columns used
        """
        if feature_cols is None:
            # Use all numeric columns except timestamp
            feature_cols = [col for col in df.columns 
                          if col not in ['timestamp', target_col] 
                          and df[col].dtype in ['int64', 'float64']]
        
        # Add target as first column
        all_cols = [target_col] + feature_cols
        
        # Extract data
        data = df[all_cols].values
        
        # Scale data
        scaled_data = self.scaler.fit_transform(data)
        
        return scaled_data, feature_cols
    
    def fit(self, train_df, feature_cols=None, target_col='energy_mw',
            validation_split=0.1, epochs=50, batch_size=32, verbose=1):
        """
        Fit LSTM model.
        
        Args:
            train_df: Training DataFrame
            feature_cols: List of feature columns
            target_col: Target column name
            validation_split: Validation split ratio
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
        """
        print(f"🚀 Training LSTM model...")
        print(f"   Sequence length: {self.sequence_length}")
        print(f"   LSTM units: {self.lstm_units}")
        
        # Prepare data
        scaled_data, self.feature_cols = self.prepare_data(
            train_df, feature_cols, target_col
        )
        
        # Create sequences
        X_train, y_train = self.create_sequences(scaled_data, target_col_idx=0)
        
        print(f"   Training sequences: {len(X_train):,}")
        print(f"   Features: {X_train.shape[2]}")
        
        # Build model if not already built
        if self.model is None:
            self.build_model(n_features=X_train.shape[2])
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                )
            ]
        )
        
        self.fitted = True
        
        print("   ✅ Model trained successfully")
        
        return self.history
    
    def predict(self, test_df, train_df=None, target_col='energy_mw'):
        """
        Make predictions on test data.
        
        Args:
            test_df: Test DataFrame
            train_df: Training DataFrame (needed for sequence initialization)
            target_col: Target column name
            
        Returns:
            Predictions array
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Prepare test data
        all_cols = [target_col] + self.feature_cols
        
        # If we have training data, concatenate for proper sequencing
        if train_df is not None:
            # Use last sequence_length rows from train + all test
            combined_df = pd.concat([
                train_df[all_cols].tail(self.sequence_length),
                test_df[all_cols]
            ])
        else:
            combined_df = test_df[all_cols]
        
        # Scale
        scaled_data = self.scaler.transform(combined_df.values)
        
        # Create sequences
        X_test, _ = self.create_sequences(scaled_data, target_col_idx=0)
        
        # Predict
        predictions_scaled = self.model.predict(X_test, verbose=0)
        
        # Inverse transform predictions
        # Create dummy array with same shape as original for inverse transform
        dummy = np.zeros((len(predictions_scaled), len(all_cols)))
        dummy[:, 0] = predictions_scaled.flatten()
        
        predictions = self.scaler.inverse_transform(dummy)[:, 0]
        
        return predictions
    
    def plot_training_history(self):
        """Plot training history."""
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        
        # Loss
        axes[0].plot(self.history.history['loss'], label='Train Loss')
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss', fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # MAE
        axes[1].plot(self.history.history['mae'], label='Train MAE')
        axes[1].plot(self.history.history['val_mae'], label='Validation MAE')
        axes[1].set_title('Model MAE', fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def save_model(self, model_path, scaler_path):
        """Save model and scaler."""
        if not self.fitted:
            raise ValueError("No fitted model to save")
        
        self.model.save(model_path)
        
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        print(f"💾 Model saved: {model_path}")
        print(f"💾 Scaler saved: {scaler_path}")
    
    def load_model(self, model_path, scaler_path):
        """Load model and scaler."""
        self.model = keras.models.load_model(model_path)
        
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        self.fitted = True
        
        print(f"📁 Model loaded: {model_path}")
        print(f"📁 Scaler loaded: {scaler_path}")