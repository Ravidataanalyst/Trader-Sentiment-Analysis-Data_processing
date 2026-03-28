"""
Data Processing Module for Trader Sentiment Analysis

This module handles data loading, cleaning, and preprocessing for both
historical trader data and market sentiment data.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    """Handle data loading and preprocessing for trader sentiment analysis."""
    
    def __init__(self):
        self.historical_data = None
        self.sentiment_data = None
        self.merged_data = None
    
    def load_historical_data(self, file_path):
        """
        Load and preprocess historical trader data.
        
        Args:
            file_path (str): Path to historical_data.csv
            
        Returns:
            pd.DataFrame: Processed historical data
        """
        try:
            # Load data
            self.historical_data = pd.read_csv(file_path)
            print(f"Loaded historical data: {self.historical_data.shape}")
            
            # Basic info
            print("\nHistorical Data Info:")
            print(self.historical_data.info())
            print(f"\nColumns: {list(self.historical_data.columns)}")
            
            # Standardize column names
            column_mapping = {
                'Account': 'account',
                'Coin': 'symbol', 
                'Execution Price': 'execution_price',
                'Size Tokens': 'size_tokens',
                'Size USD': 'size_usd',
                'Side': 'side',
                'Timestamp IST': 'timestamp_ist',
                'Start Position': 'start_position',
                'Direction': 'direction',
                'Closed PnL': 'closed_pnl',
                'Transaction Hash': 'transaction_hash',
                'Order ID': 'order_id',
                'Crossed': 'crossed',
                'Fee': 'fee',
                'Trade ID': 'trade_id',
                'Timestamp': 'timestamp'
            }
            
            # Apply column mapping
            self.historical_data = self.historical_data.rename(columns=column_mapping)
            
            # Convert timestamp columns
            if 'timestamp' in self.historical_data.columns:
                # Handle Unix timestamp - check if it's in seconds or milliseconds
                timestamp_values = self.historical_data['timestamp'].dropna()
                if len(timestamp_values) > 0:
                    first_timestamp = timestamp_values.iloc[0]
                    # If timestamp is very large, it's likely in milliseconds
                    if first_timestamp > 1e12:  # Milliseconds
                        self.historical_data['time'] = pd.to_datetime(self.historical_data['timestamp'], unit='ms')
                    elif first_timestamp > 1e10:  # Microseconds
                        self.historical_data['time'] = pd.to_datetime(self.historical_data['timestamp'], unit='us')
                    else:  # Seconds
                        self.historical_data['time'] = pd.to_datetime(self.historical_data['timestamp'], unit='s')
                else:
                    self.historical_data['time'] = pd.NaT
                self.historical_data['date'] = self.historical_data['time'].dt.date
            elif 'timestamp_ist' in self.historical_data.columns:
                try:
                    self.historical_data['time'] = pd.to_datetime(self.historical_data['timestamp_ist'], format='%d-%m-%Y %H:%M')
                except:
                    # Try alternative formats
                    self.historical_data['time'] = pd.to_datetime(self.historical_data['timestamp_ist'])
                self.historical_data['date'] = self.historical_data['time'].dt.date
            
            # Convert PnL to numeric
            if 'closed_pnl' in self.historical_data.columns:
                self.historical_data['closed_pnl'] = pd.to_numeric(self.historical_data['closed_pnl'], errors='coerce')
            
            # Create profitability flag
            if 'closed_pnl' in self.historical_data.columns:
                self.historical_data['is_profitable'] = (self.historical_data['closed_pnl'] > 0).astype(int)
            
            # Handle missing values
            print(f"\nMissing values:\n{self.historical_data.isnull().sum()}")
            
            return self.historical_data
            
        except Exception as e:
            print(f"Error loading historical data: {e}")
            return None
    
    def load_sentiment_data(self, file_path):
        """
        Load and preprocess market sentiment data.
        
        Args:
            file_path (str): Path to fear_greed_index.csv
            
        Returns:
            pd.DataFrame: Processed sentiment data
        """
        try:
            # Load data
            self.sentiment_data = pd.read_csv(file_path)
            print(f"Loaded sentiment data: {self.sentiment_data.shape}")
            
            # Basic info
            print("\nSentiment Data Info:")
            print(self.sentiment_data.info())
            print(f"\nColumns: {list(self.sentiment_data.columns)}")
            
            # Convert timestamp and date columns
            if 'timestamp' in self.sentiment_data.columns:
                # Convert Unix timestamp to datetime
                self.sentiment_data['datetime'] = pd.to_datetime(self.sentiment_data['timestamp'], unit='s')
                self.sentiment_data['date'] = self.sentiment_data['datetime'].dt.date
                self.sentiment_data['Date'] = self.sentiment_data['datetime']
            elif 'date' in self.sentiment_data.columns:
                self.sentiment_data['date'] = pd.to_datetime(self.sentiment_data['date']).dt.date
                self.sentiment_data['Date'] = pd.to_datetime(self.sentiment_data['date'])
            
            # Convert classification to numeric sentiment score
            if 'classification' in self.sentiment_data.columns:
                sentiment_mapping = {
                    'Extreme Fear': -2,
                    'Fear': -1,
                    'Neutral': 0,
                    'Greed': 1,
                    'Extreme Greed': 2
                }
                self.sentiment_data['sentiment_score'] = self.sentiment_data['classification'].map(sentiment_mapping)
                self.sentiment_data['Classification'] = self.sentiment_data['classification']
            
            # Handle missing values
            print(f"\nMissing values:\n{self.sentiment_data.isnull().sum()}")
            
            return self.sentiment_data
            
        except Exception as e:
            print(f"Error loading sentiment data: {e}")
            return None
    
    def merge_datasets(self):
        """
        Merge historical trader data with sentiment data based on date.
        
        Returns:
            pd.DataFrame: Merged dataset
        """
        if self.historical_data is None or self.sentiment_data is None:
            print("Please load both datasets first.")
            return None
        
        try:
            # Merge on date
            self.merged_data = pd.merge(
                self.historical_data,
                self.sentiment_data,
                on='date',
                how='left'
            )
            
            print(f"Merged dataset shape: {self.merged_data.shape}")
            print(f"\nMerged dataset columns: {list(self.merged_data.columns)}")
            
            # Handle missing sentiment data (forward fill)
            if 'sentiment_score' in self.merged_data.columns:
                self.merged_data['sentiment_score'] = self.merged_data['sentiment_score'].ffill()
                self.merged_data['Classification'] = self.merged_data['Classification'].ffill()
            
            return self.merged_data
            
        except Exception as e:
            print(f"Error merging datasets: {e}")
            return None
    
    def create_features(self):
        """
        Create additional features for analysis.
        
        Returns:
            pd.DataFrame: Dataset with engineered features
        """
        if self.merged_data is None:
            print("Please merge datasets first.")
            return None
        
        try:
            df = self.merged_data.copy()
            
            # Time-based features
            if 'time' in df.columns:
                df['hour'] = df['time'].dt.hour
                df['day_of_week'] = df['time'].dt.dayofweek
                df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
            
            # Trading features
            if 'size_tokens' in df.columns and 'execution_price' in df.columns:
                df['notional_value'] = df['size_tokens'] * df['execution_price']
            elif 'size_usd' in df.columns:
                df['notional_value'] = df['size_usd']
            else:
                df['notional_value'] = df.get('size_tokens', 0)  # Fallback
            
            # Performance metrics
            if 'closed_pnl' in df.columns:
                df['pnl_absolute'] = abs(df['closed_pnl'])
                df['is_profitable'] = (df['closed_pnl'] > 0).astype(int)
                df['size'] = df.get('size_tokens', 1)  # Use size_tokens as size
            
            # Sentiment-based features
            if 'sentiment_score' in df.columns:
                df['sentiment_regime'] = pd.cut(
                    df['sentiment_score'],
                    bins=[-3, -1.5, -0.5, 0.5, 1.5, 3],
                    labels=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
                )
            
            # Side-based features
            if 'side' in df.columns:
                df['is_buy'] = (df['side'] == 'BUY').astype(int)
            
            self.merged_data = df
            print("Features created successfully")
            return self.merged_data
            
        except Exception as e:
            print(f"Error creating features: {e}")
            return None
    
    def get_data_summary(self):
        """
        Get comprehensive summary of the processed data.
        
        Returns:
            dict: Summary statistics
        """
        if self.merged_data is None:
            return "No data available. Please load and process data first."
        
        summary = {
            'shape': self.merged_data.shape,
            'date_range': {
                'start': self.merged_data['date'].min() if 'date' in self.merged_data.columns else None,
                'end': self.merged_data['date'].max() if 'date' in self.merged_data.columns else None
            },
            'unique_traders': self.merged_data['account'].nunique() if 'account' in self.merged_data.columns else None,
            'unique_symbols': self.merged_data['symbol'].nunique() if 'symbol' in self.merged_data.columns else None,
            'sentiment_distribution': self.merged_data['Classification'].value_counts().to_dict() if 'Classification' in self.merged_data.columns else None,
            'total_trades': len(self.merged_data),
            'profitable_trades': self.merged_data['is_profitable'].sum() if 'is_profitable' in self.merged_data.columns else None
        }
        
        return summary
