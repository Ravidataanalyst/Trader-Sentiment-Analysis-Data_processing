"""
Sentiment Analysis Module for Trader Behavior Insights

This module analyzes the relationship between market sentiment and trader performance,
identifying patterns and correlations between Fear/Greed index and trading behavior.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

class SentimentAnalyzer:
    """Analyze relationship between market sentiment and trader performance."""
    
    def __init__(self, data):
        """
        Initialize with merged dataset.
        
        Args:
            data (pd.DataFrame): Merged trader and sentiment data
        """
        self.data = data.copy()
        self.sentiment_performance = None
        self.trader_clusters = None
    
    def sentiment_performance_analysis(self):
        """
        Analyze trader performance across different sentiment regimes.
        
        Returns:
            pd.DataFrame: Performance metrics by sentiment
        """
        if 'sentiment_score' not in self.data.columns or 'closed_pnl' not in self.data.columns:
            print("Required columns not found in data")
            return None
        
        # Group by sentiment regime
        sentiment_groups = self.data.groupby('Classification').agg({
            'closed_pnl': ['mean', 'median', 'std', 'count', 'sum'],
            'is_profitable': 'mean',
            'notional_value': 'mean' if 'notional_value' in self.data.columns else lambda x: 0,
            'size': 'mean' if 'size' in self.data.columns else lambda x: 1
        }).round(4)
        
        sentiment_groups.columns = ['_'.join(col).strip() for col in sentiment_groups.columns]
        
        self.sentiment_performance = sentiment_groups
        return sentiment_groups
    
    def sentiment_correlation_analysis(self):
        """
        Calculate correlations between sentiment and trading metrics.
        
        Returns:
            dict: Correlation results
        """
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        sentiment_correlations = {}
        
        if 'sentiment_score' in self.data.columns:
            sentiment_data = self.data['sentiment_score'].dropna()
            
            for col in numeric_cols:
                if col != 'sentiment_score':
                    col_data = self.data[col].dropna()
                    
                    # Align the data to have same indices
                    common_indices = sentiment_data.index.intersection(col_data.index)
                    if len(common_indices) > 1:  # Need at least 2 points for correlation
                        sentiment_aligned = sentiment_data.loc[common_indices]
                        col_aligned = col_data.loc[common_indices]
                        
                        try:
                            correlation, p_value = stats.pearsonr(sentiment_aligned, col_aligned)
                            sentiment_correlations[col] = {
                                'correlation': correlation,
                                'p_value': p_value,
                                'significant': p_value < 0.05
                            }
                        except:
                            sentiment_correlations[col] = {
                                'correlation': 0,
                                'p_value': 1,
                                'significant': False
                            }
        
        return sentiment_correlations
    
    def trader_behavior_by_sentiment(self):
        """
        Analyze how trader behavior changes across sentiment regimes.
        
        Returns:
            pd.DataFrame: Behavioral metrics by sentiment
        """
        behavior_metrics = ['size', 'notional_value']
        if 'size_tokens' in self.data.columns:
            behavior_metrics.insert(0, 'size_tokens')
        if 'size_usd' in self.data.columns:
            behavior_metrics.insert(0, 'size_usd')
        
        # Filter to only existing columns
        available_metrics = [col for col in behavior_metrics if col in self.data.columns]
        
        if not available_metrics:
            print("No behavior metrics found in data")
            return None
        
        behavior_analysis = self.data.groupby('Classification')[available_metrics].agg([
            'mean', 'median', 'std'
        ]).round(4)
        
        behavior_analysis.columns = ['_'.join(col).strip() for col in behavior_analysis.columns]
        
        return behavior_analysis
    
    def sentiment_timing_analysis(self):
        """
        Analyze if traders perform better by timing sentiment changes.
        
        Returns:
            pd.DataFrame: Timing analysis results
        """
        if 'time' not in self.data.columns:
            return None
        
        # Sort by time
        df_sorted = self.data.sort_values('time')
        
        # Identify sentiment changes
        df_sorted['sentiment_change'] = df_sorted['sentiment_score'].diff()
        
        # Analyze performance around sentiment changes
        change_analysis = df_sorted.groupby(df_sorted['sentiment_change'].round(1)).agg({
            'closed_pnl': ['mean', 'count'],
            'is_profitable': 'mean'
        }).round(4)
        
        change_analysis.columns = ['_'.join(col).strip() for col in change_analysis.columns]
        
        return change_analysis
    
    def cluster_traders_by_sentiment_response(self, n_clusters=5):
        """
        Cluster traders based on their response to market sentiment.
        
        Args:
            n_clusters (int): Number of clusters to create
            
        Returns:
            pd.DataFrame: Trader clusters with characteristics
        """
        # Calculate trader-level metrics by sentiment
        trader_sentiment_metrics = self.data.groupby(['account', 'Classification']).agg({
            'closedPnL': ['mean', 'sum', 'count'],
            'is_profitable': 'mean',
            'size': 'mean',
            'leverage': 'mean' if 'leverage' in self.data.columns else lambda x: 1
        }).round(4)
        
        trader_sentiment_metrics.columns = ['_'.join(col).strip() for col in trader_sentiment_metrics.columns]
        
        # Pivot to have sentiment regimes as columns
        trader_pivot = trader_sentiment_metrics.reset_index().pivot(
            index='account',
            columns='Classification',
            values=['closedPnL_mean', 'is_profitable_mean', 'size_mean']
        )
        
        # Flatten column names
        trader_pivot.columns = [f'{col[0]}_{col[1]}' for col in trader_pivot.columns]
        
        # Handle missing values
        trader_pivot = trader_pivot.fillna(0)
        
        # Standardize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(trader_pivot)
        
        # Cluster
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(features_scaled)
        
        # Add cluster labels
        trader_pivot['cluster'] = clusters
        
        self.trader_clusters = trader_pivot
        return trader_pivot
    
    def sentiment_regime_analysis(self):
        """
        Deep dive into specific sentiment regimes.
        
        Returns:
            dict: Analysis by sentiment regime
        """
        regimes = {}
        
        for sentiment in self.data['Classification'].unique():
            sentiment_data = self.data[self.data['Classification'] == sentiment]
            
            regime_analysis = {
                'total_trades': len(sentiment_data),
                'unique_traders': sentiment_data['account'].nunique(),
                'avg_pnl': sentiment_data['closedPnL'].mean(),
                'profitability_rate': sentiment_data['is_profitable'].mean(),
                'avg_trade_size': sentiment_data['size'].mean() if 'size' in sentiment_data.columns else None,
                'avg_leverage': sentiment_data['leverage'].mean() if 'leverage' in sentiment_data.columns else None,
                'top_performers': self._get_top_performers(sentiment_data, top_n=5)
            }
            
            regimes[sentiment] = regime_analysis
        
        return regimes
    
    def _get_top_performers(self, data, top_n=5):
        """Get top performing traders for a sentiment regime."""
        trader_performance = data.groupby('account').agg({
            'closedPnL': 'sum',
            'is_profitable': 'mean',
            'size': 'count'
        }).sort_values('closedPnL', ascending=False)
        
        return trader_performance.head(top_n).to_dict('index')
    
    def generate_insights(self):
        """
        Generate key insights from sentiment analysis.
        
        Returns:
            list: Key findings and insights
        """
        insights = []
        
        # Performance by sentiment
        if self.sentiment_performance is not None:
            best_sentiment = self.sentiment_performance['closed_pnl_mean'].idxmax()
            worst_sentiment = self.sentiment_performance['closed_pnl_mean'].idxmin()
            
            insights.append(f"Traders perform best during {best_sentiment} sentiment")
            insights.append(f"Traders perform worst during {worst_sentiment} sentiment")
        
        # Correlation insights
        correlations = self.sentiment_correlation_analysis()
        significant_corrs = [k for k, v in correlations.items() if v['significant']]
        
        if significant_corrs:
            insights.append(f"Sentiment significantly correlates with {len(significant_corrs)} trading metrics")
        
        # Cluster insights
        if self.trader_clusters is not None:
            cluster_sizes = self.trader_clusters['cluster'].value_counts()
            dominant_cluster = cluster_sizes.index[0]
            insights.append(f"Most traders ({cluster_sizes.iloc[0]} accounts) belong to cluster {dominant_cluster}")
        
        return insights
