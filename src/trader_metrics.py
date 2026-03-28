"""
Trader Metrics Module for Performance Analysis

This module calculates various trader performance metrics and analyzes
trading patterns across different market conditions.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class TraderMetrics:
    """Calculate and analyze trader performance metrics."""
    
    def __init__(self, data):
        """
        Initialize with trader data.
        
        Args:
            data (pd.DataFrame): Trader data with performance metrics
        """
        self.data = data.copy()
        self.trader_metrics = None
        self.symbol_metrics = None
    
    def calculate_trader_performance_metrics(self):
        """
        Calculate comprehensive performance metrics for each trader.
        
        Returns:
            pd.DataFrame: Trader performance metrics
        """
        trader_metrics = self.data.groupby('account').agg({
            'closed_pnl': ['sum', 'mean', 'std', 'count'],
            'is_profitable': ['mean', 'sum'],
            'size': ['mean', 'sum', 'std'] if 'size' in self.data.columns else lambda x: 0,
            'notional_value': 'sum' if 'notional_value' in self.data.columns else lambda x: 0,
            'symbol': 'nunique',
            'time': ['min', 'max'] if 'time' in self.data.columns else lambda x: None
        }).round(4)
        
        # Flatten column names
        trader_metrics.columns = ['_'.join(col).strip() for col in trader_metrics.columns]
        
        # Calculate additional metrics
        trader_metrics['win_rate'] = trader_metrics['is_profitable_mean']
        trader_metrics['total_trades'] = trader_metrics['closed_pnl_count']
        trader_metrics['avg_trade_pnl'] = trader_metrics['closed_pnl_mean']
        trader_metrics['total_pnl'] = trader_metrics['closed_pnl_sum']
        trader_metrics['pnl_volatility'] = trader_metrics['closed_pnl_std']
        
        # Risk-adjusted metrics
        trader_metrics['sharpe_ratio'] = trader_metrics['avg_trade_pnl'] / (trader_metrics['pnl_volatility'] + 1e-8)
        trader_metrics['profit_factor'] = self._calculate_profit_factor(trader_metrics)
        
        # Consistency metrics
        trader_metrics['consistency_score'] = self._calculate_consistency_score(trader_metrics)
        
        # Activity metrics
        if 'time_min' in trader_metrics.columns and 'time_max' in trader_metrics.columns:
            trader_metrics['trading_days'] = (
                pd.to_datetime(trader_metrics['time_max']) - 
                pd.to_datetime(trader_metrics['time_min'])
            ).dt.days + 1
            trader_metrics['trades_per_day'] = trader_metrics['total_trades'] / trader_metrics['trading_days']
        
        self.trader_metrics = trader_metrics
        return trader_metrics
    
    def calculate_symbol_performance_metrics(self):
        """
        Calculate performance metrics for each trading symbol.
        
        Returns:
            pd.DataFrame: Symbol performance metrics
        """
        symbol_metrics = self.data.groupby('symbol').agg({
            'closed_pnl': ['sum', 'mean', 'count'],
            'is_profitable': 'mean',
            'size': ['mean', 'sum'] if 'size' in self.data.columns else lambda x: 0,
            'notional_value': 'sum' if 'notional_value' in self.data.columns else lambda x: 0,
            'account': 'nunique'
        }).round(4)
        
        # Flatten column names
        symbol_metrics.columns = ['_'.join(col).strip() for col in symbol_metrics.columns]
        
        # Additional metrics
        symbol_metrics['total_trades'] = symbol_metrics['closed_pnl_count']
        symbol_metrics['unique_traders'] = symbol_metrics['account_nunique']
        symbol_metrics['avg_pnl_per_trade'] = symbol_metrics['closed_pnl_mean']
        symbol_metrics['total_pnl'] = symbol_metrics['closed_pnl_sum']
        symbol_metrics['win_rate'] = symbol_metrics['is_profitable_mean']
        
        self.symbol_metrics = symbol_metrics
        return symbol_metrics
    
    def sentiment_adjusted_performance(self):
        """
        Calculate performance metrics adjusted for market sentiment.
        
        Returns:
            pd.DataFrame: Sentiment-adjusted trader metrics
        """
        if 'sentiment_score' not in self.data.columns:
            print("Sentiment data not available")
            return None
        
        # Calculate trader performance by sentiment
        sentiment_performance = self.data.groupby(['account', 'Classification']).agg({
            'closed_pnl': ['sum', 'mean', 'count'],
            'is_profitable': 'mean',
            'size': 'mean' if 'size' in self.data.columns else lambda x: 1
        }).round(4)
        
        sentiment_performance.columns = ['_'.join(col).strip() for col in sentiment_performance.columns]
        
        # Calculate sentiment-adjusted returns
        sentiment_performance['sentiment_adjusted_pnl'] = sentiment_performance['closed_pnl_mean'] / (
            self.data.groupby('Classification')['closed_pnl'].mean() + 1e-8
        )
        
        return sentiment_performance.reset_index()
    
    def identify_top_performers(self, metric='total_pnl', top_n=10):
        """
        Identify top performing traders based on specified metric.
        
        Args:
            metric (str): Performance metric to rank by
            top_n (int): Number of top performers to return
            
        Returns:
            pd.DataFrame: Top performing traders
        """
        if self.trader_metrics is None:
            self.calculate_trader_performance_metrics()
        
        return self.trader_metrics.nlargest(top_n, metric)
    
    def identify_consistent_performers(self, min_trades=10, top_n=10):
        """
        Identify consistently profitable traders.
        
        Args:
            min_trades (int): Minimum number of trades required
            top_n (int): Number of consistent performers to return
            
        Returns:
            pd.DataFrame: Consistent performers
        """
        if self.trader_metrics is None:
            self.calculate_trader_performance_metrics()
        
        consistent = self.trader_metrics[
            (self.trader_metrics['total_trades'] >= min_trades) &
            (self.trader_metrics['win_rate'] > 0.5) &
            (self.trader_metrics['total_pnl'] > 0)
        ].sort_values('consistency_score', ascending=False)
        
        return consistent.head(top_n)
    
    def calculate_risk_metrics(self):
        """
        Calculate risk-related metrics for traders.
        
        Returns:
            pd.DataFrame: Risk metrics
        """
        if self.trader_metrics is None:
            self.calculate_trader_performance_metrics()
        
        risk_metrics = self.trader_metrics.copy()
        
        # Calculate maximum drawdown (simplified)
        risk_metrics['risk_score'] = (
            risk_metrics['pnl_volatility'] / 
            (risk_metrics['avg_trade_pnl'].abs() + 1e-8)
        )
        
        # Risk categories
        risk_metrics['risk_category'] = pd.cut(
            risk_metrics['risk_score'],
            bins=[0, 1, 2, 5, float('inf')],
            labels=['Low', 'Medium', 'High', 'Very High']
        )
        
        return risk_metrics
    
    def trading_pattern_analysis(self):
        """
        Analyze trading patterns by time and sentiment.
        
        Returns:
            dict: Trading pattern insights
        """
        patterns = {}
        
        # Time-based patterns
        if 'hour' in self.data.columns:
            hourly_patterns = self.data.groupby('hour').agg({
                'closedPnL': 'mean',
                'is_profitable': 'mean',
                'size': 'count'
            }).round(4)
            patterns['hourly'] = hourly_patterns
        
        # Day of week patterns
        if 'day_of_week' in self.data.columns:
            daily_patterns = self.data.groupby('day_of_week').agg({
                'closedPnL': 'mean',
                'is_profitable': 'mean',
                'size': 'count'
            }).round(4)
            patterns['daily'] = daily_patterns
        
        # Sentiment-based patterns
        if 'Classification' in self.data.columns:
            sentiment_patterns = self.data.groupby('Classification').agg({
                'closedPnL': 'mean',
                'is_profitable': 'mean',
                'size': 'count'
            }).round(4)
            patterns['sentiment'] = sentiment_patterns
        
        return patterns
    
    def generate_performance_report(self):
        """
        Generate comprehensive performance report.
        
        Returns:
            dict: Performance summary
        """
        if self.trader_metrics is None:
            self.calculate_trader_performance_metrics()
        
        report = {
            'total_traders': len(self.trader_metrics),
            'total_trades': self.trader_metrics['total_trades'].sum(),
            'avg_trades_per_trader': self.trader_metrics['total_trades'].mean(),
            'profitable_traders': (self.trader_metrics['total_pnl'] > 0).sum(),
            'profitable_trader_percentage': ((self.trader_metrics['total_pnl'] > 0).mean() * 100).round(2),
            'avg_win_rate': self.trader_metrics['win_rate'].mean(),
            'avg_sharpe_ratio': self.trader_metrics['sharpe_ratio'].mean(),
            'top_performer_pnl': self.trader_metrics['total_pnl'].max(),
            'worst_performer_pnl': self.trader_metrics['total_pnl'].min(),
            'total_market_pnl': self.trader_metrics['total_pnl'].sum()
        }
        
        return report
    
    def _calculate_profit_factor(self, trader_metrics):
        """Calculate profit factor for traders."""
        # Simplified profit factor calculation
        profit_factor = trader_metrics['total_pnl'] / (
            trader_metrics['total_pnl'].abs() - trader_metrics['total_pnl'] + 1e-8
        )
        return profit_factor
    
    def _calculate_consistency_score(self, trader_metrics):
        """Calculate consistency score based on win rate and volatility."""
        # Higher win rate and lower volatility = higher consistency
        consistency = trader_metrics['win_rate'] / (trader_metrics['pnl_volatility'] + 1e-8)
        return consistency
