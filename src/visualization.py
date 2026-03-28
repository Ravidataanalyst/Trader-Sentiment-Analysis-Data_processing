"""
Visualization Module for Trader Sentiment Analysis

This module creates comprehensive visualizations for analyzing the relationship
between market sentiment and trader performance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style
try:
    plt.style.use('seaborn-v0_8')
except:
    try:
        plt.style.use('seaborn')
    except:
        plt.style.use('default')
sns.set_palette("husl")

class SentimentVisualizer:
    """Create visualizations for sentiment and trader performance analysis."""
    
    def __init__(self, data):
        """
        Initialize with processed data.
        
        Args:
            data (pd.DataFrame): Processed trader and sentiment data
        """
        self.data = data.copy()
    
    def plot_sentiment_distribution(self, figsize=(12, 8)):
        """
        Plot distribution of market sentiment over time.
        
        Args:
            figsize (tuple): Figure size
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Sentiment over time
        if 'Date' in self.data.columns:
            sentiment_time = self.data.groupby('Date')['sentiment_score'].mean().reset_index()
            axes[0, 0].plot(sentiment_time['Date'], sentiment_time['sentiment_score'])
            axes[0, 0].set_title('Market Sentiment Over Time')
            axes[0, 0].set_xlabel('Date')
            axes[0, 0].set_ylabel('Sentiment Score')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Sentiment distribution
        if 'Classification' in self.data.columns:
            self.data['Classification'].value_counts().plot(
                kind='pie', ax=axes[0, 1], autopct='%1.1f%%'
            )
            axes[0, 1].set_title('Sentiment Distribution')
        
        # PnL by sentiment
        if 'closed_pnl' in self.data.columns and 'Classification' in self.data.columns:
            sns.boxplot(data=self.data, x='Classification', y='closed_pnl', ax=axes[1, 0])
            axes[1, 0].set_title('PnL Distribution by Sentiment')
            axes[1, 0].set_xlabel('Sentiment')
            axes[1, 0].set_ylabel('PnL')
        
        # Win rate by sentiment
        if 'is_profitable' in self.data.columns and 'Classification' in self.data.columns:
            win_rate = self.data.groupby('Classification')['is_profitable'].mean()
            win_rate.plot(kind='bar', ax=axes[1, 1])
            axes[1, 1].set_title('Win Rate by Sentiment')
            axes[1, 1].set_xlabel('Sentiment')
            axes[1, 1].set_ylabel('Win Rate')
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def plot_performance_by_sentiment(self, figsize=(15, 10)):
        """
        Create comprehensive performance plots by sentiment regime.
        
        Args:
            figsize (tuple): Figure size
        """
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        # Average PnL by sentiment
        pnl_sentiment = self.data.groupby('Classification')['closed_pnl'].mean()
        colors = ['red', 'orange', 'yellow', 'lightgreen', 'green'][:len(pnl_sentiment)]
        pnl_sentiment.plot(kind='bar', ax=axes[0, 0], color=colors)
        axes[0, 0].set_title('Average PnL by Sentiment')
        axes[0, 0].set_ylabel('Average PnL')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Total PnL by sentiment
        total_pnl_sentiment = self.data.groupby('Classification')['closed_pnl'].sum()
        total_pnl_sentiment.plot(kind='bar', ax=axes[0, 1], color=colors)
        axes[0, 1].set_title('Total PnL by Sentiment')
        axes[0, 1].set_ylabel('Total PnL')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Win rate by sentiment
        win_rate_sentiment = self.data.groupby('Classification')['is_profitable'].mean()
        win_rate_sentiment.plot(kind='bar', ax=axes[0, 2])
        axes[0, 2].set_title('Win Rate by Sentiment')
        axes[0, 2].set_ylabel('Win Rate')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # Trade count by sentiment
        trade_count = self.data.groupby('Classification').size()
        trade_count.plot(kind='bar', ax=axes[1, 0])
        axes[1, 0].set_title('Number of Trades by Sentiment')
        axes[1, 0].set_ylabel('Trade Count')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Average trade size by sentiment
        if 'size' in self.data.columns:
            avg_size = self.data.groupby('Classification')['size'].mean()
            avg_size.plot(kind='bar', ax=axes[1, 1])
            axes[1, 1].set_title('Average Trade Size by Sentiment')
            axes[1, 1].set_ylabel('Average Size')
            axes[1, 1].tick_params(axis='x', rotation=45)
        elif 'size_tokens' in self.data.columns:
            avg_size = self.data.groupby('Classification')['size_tokens'].mean()
            avg_size.plot(kind='bar', ax=axes[1, 1])
            axes[1, 1].set_title('Average Trade Size by Sentiment')
            axes[1, 1].set_ylabel('Average Size (Tokens)')
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Notional value by sentiment
        if 'notional_value' in self.data.columns:
            avg_notional = self.data.groupby('Classification')['notional_value'].mean()
            avg_notional.plot(kind='bar', ax=axes[1, 2])
            axes[1, 2].set_title('Average Notional Value by Sentiment')
            axes[1, 2].set_ylabel('Average Notional Value')
            axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def plot_trader_performance_distribution(self, figsize=(15, 8)):
        """
        Plot distribution of trader performance metrics.
        
        Args:
            figsize (tuple): Figure size
        """
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        # Calculate trader metrics
        trader_pnl = self.data.groupby('account')['closed_pnl'].sum()
        trader_win_rate = self.data.groupby('account')['is_profitable'].mean()
        trader_trade_count = self.data.groupby('account').size()
        
        # PnL distribution
        axes[0, 0].hist(trader_pnl, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Trader Total PnL Distribution')
        axes[0, 0].set_xlabel('Total PnL')
        axes[0, 0].set_ylabel('Number of Traders')
        axes[0, 0].axvline(trader_pnl.mean(), color='red', linestyle='--', label='Mean')
        axes[0, 0].legend()
        
        # Win rate distribution
        axes[0, 1].hist(trader_win_rate, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Trader Win Rate Distribution')
        axes[0, 1].set_xlabel('Win Rate')
        axes[0, 1].set_ylabel('Number of Traders')
        axes[0, 1].axvline(trader_win_rate.mean(), color='red', linestyle='--', label='Mean')
        axes[0, 1].legend()
        
        # Trade count distribution
        axes[0, 2].hist(trader_trade_count, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 2].set_title('Trader Trade Count Distribution')
        axes[0, 2].set_xlabel('Number of Trades')
        axes[0, 2].set_ylabel('Number of Traders')
        axes[0, 2].axvline(trader_trade_count.mean(), color='red', linestyle='--', label='Mean')
        axes[0, 2].legend()
        
        # Scatter: PnL vs Win Rate
        axes[1, 0].scatter(trader_win_rate, trader_pnl, alpha=0.6)
        axes[1, 0].set_title('PnL vs Win Rate')
        axes[1, 0].set_xlabel('Win Rate')
        axes[1, 0].set_ylabel('Total PnL')
        
        # Scatter: PnL vs Trade Count
        axes[1, 1].scatter(trader_trade_count, trader_pnl, alpha=0.6)
        axes[1, 1].set_title('PnL vs Trade Count')
        axes[1, 1].set_xlabel('Number of Trades')
        axes[1, 1].set_ylabel('Total PnL')
        
        # Scatter: Win Rate vs Trade Count
        axes[1, 2].scatter(trader_trade_count, trader_win_rate, alpha=0.6)
        axes[1, 2].set_title('Win Rate vs Trade Count')
        axes[1, 2].set_xlabel('Number of Trades')
        axes[1, 2].set_ylabel('Win Rate')
        
        plt.tight_layout()
        plt.show()
    
    def plot_sentiment_heatmap(self, figsize=(12, 8)):
        """
        Create heatmap of performance metrics by sentiment and time.
        
        Args:
            figsize (tuple): Figure size
        """
        # Create pivot table for heatmap
        if 'hour' in self.data.columns and 'Classification' in self.data.columns:
            heatmap_data = self.data.groupby(['hour', 'Classification'])['closedPnL'].mean().unstack()
            
            plt.figure(figsize=figsize)
            sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='RdYlGn', center=0)
            plt.title('Average PnL by Hour and Sentiment')
            plt.xlabel('Sentiment')
            plt.ylabel('Hour of Day')
            plt.show()
    
    def plot_interactive_sentiment_performance(self):
        """
        Create interactive plot using Plotly.
        """
        if 'Date' in self.data.columns:
            # Aggregate data by date
            daily_data = self.data.groupby('Date').agg({
                'closedPnL': 'sum',
                'sentiment_score': 'mean',
                'is_profitable': 'mean',
                'size': 'count'
            }).reset_index()
            
            # Create subplot
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Daily PnL and Sentiment', 'Win Rate and Trade Volume'),
                vertical_spacing=0.1
            )
            
            # PnL and Sentiment
            fig.add_trace(
                go.Scatter(x=daily_data['Date'], y=daily_data['closedPnL'], 
                          name='Daily PnL', line=dict(color='blue')),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=daily_data['Date'], y=daily_data['sentiment_score']*1000, 
                          name='Sentiment Score (x1000)', line=dict(color='red', dash='dash')),
                row=1, col=1
            )
            
            # Win Rate and Trade Volume
            fig.add_trace(
                go.Scatter(x=daily_data['Date'], y=daily_data['is_profitable'], 
                          name='Win Rate', line=dict(color='green')),
                row=2, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=daily_data['Date'], y=daily_data['size']/100, 
                          name='Trade Volume (x100)', line=dict(color='orange')),
                row=2, col=1
            )
            
            fig.update_layout(
                title='Interactive Sentiment and Performance Analysis',
                height=600,
                showlegend=True
            )
            
            fig.show()
    
    def plot_top_performers_analysis(self, top_n=10, figsize=(15, 10)):
        """
        Analyze and visualize top performers.
        
        Args:
            top_n (int): Number of top performers to analyze
            figsize (tuple): Figure size
        """
        # Calculate trader metrics
        trader_metrics = self.data.groupby('account').agg({
            'closed_pnl': 'sum',
            'is_profitable': 'mean',
            'size': 'count' if 'size' in self.data.columns else lambda x: len(x)
        }).sort_values('closed_pnl', ascending=False).head(top_n)
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Top performers PnL
        trader_metrics['closed_pnl'].plot(kind='bar', ax=axes[0, 0])
        axes[0, 0].set_title(f'Top {top_n} Traders by Total PnL')
        axes[0, 0].set_ylabel('Total PnL')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Top performers Win Rate
        trader_metrics['is_profitable'].plot(kind='bar', ax=axes[0, 1])
        axes[0, 1].set_title(f'Top {top_n} Traders Win Rate')
        axes[0, 1].set_ylabel('Win Rate')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Trade count
        trader_metrics['size'].plot(kind='bar', ax=axes[1, 0])
        axes[1, 0].set_title(f'Top {top_n} Traders Trade Count')
        axes[1, 0].set_ylabel('Number of Trades')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # PnL per trade
        pnl_per_trade = trader_metrics['closed_pnl'] / trader_metrics['size']
        pnl_per_trade.plot(kind='bar', ax=axes[1, 1])
        axes[1, 1].set_title(f'Top {top_n} Traders PnL per Trade')
        axes[1, 1].set_ylabel('PnL per Trade')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def plot_correlation_matrix(self, figsize=(12, 8)):
        """
        Plot correlation matrix of key metrics.
        
        Args:
            figsize (tuple): Figure size
        """
        # Select numeric columns
        numeric_cols = ['closed_pnl', 'sentiment_score', 'is_profitable']
        if 'size' in self.data.columns:
            numeric_cols.append('size')
        elif 'size_tokens' in self.data.columns:
            numeric_cols.append('size_tokens')
        if 'size_usd' in self.data.columns:
            numeric_cols.append('size_usd')
        if 'notional_value' in self.data.columns:
            numeric_cols.append('notional_value')
        if 'execution_price' in self.data.columns:
            numeric_cols.append('execution_price')
        if 'fee' in self.data.columns:
            numeric_cols.append('fee')
        
        # Filter to only existing columns
        available_cols = [col for col in numeric_cols if col in self.data.columns]
        
        if not available_cols:
            print("No numeric columns available for correlation matrix")
            return
        
        # Calculate correlation matrix
        corr_matrix = self.data[available_cols].corr()
        
        # Plot heatmap
        plt.figure(figsize=figsize)
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('Correlation Matrix of Key Metrics')
        plt.tight_layout()
        plt.show()
    
    def save_all_plots(self, output_dir='plots'):
        """
        Save all plots to files.
        
        Args:
            output_dir (str): Directory to save plots
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # This would save all plots - implementation depends on specific requirements
        print(f"Plots would be saved to {output_dir} directory")
