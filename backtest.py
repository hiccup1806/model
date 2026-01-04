#!/usr/bin/env python3
"""
EMA Crossover Backtesting System with Black-Scholes Benchmark
"""

import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import json
import os
from black_scholes import BlackScholes, BlackScholesStrategy


class EMACrossoverStrategy:
    """EMA Crossover Trading Strategy"""
    
    def __init__(self, fast_period: int = 12, slow_period: int = 26):
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.position = 0
        self.entry_price = 0.0
        self.trades = []
        
    def calculate_signals(self, prices: pd.Series) -> pd.DataFrame:
        """Calculate EMA and trading signals"""
        df = pd.DataFrame({'price': prices})
        
        df['ema_fast'] = df['price'].ewm(span=self.fast_period, adjust=False).mean()
        df['ema_slow'] = df['price'].ewm(span=self.slow_period, adjust=False).mean()
        
        df['signal'] = 0
        df.loc[df['ema_fast'] > df['ema_slow'], 'signal'] = 1
        df.loc[df['ema_fast'] < df['ema_slow'], 'signal'] = -1
        
        df['position'] = df['signal'].diff()
        
        return df
    
    def backtest(self, prices: pd.Series, initial_capital: float = 10000.0) -> Dict:
        """Run backtest on price series"""
        df = self.calculate_signals(prices)
        
        equity = initial_capital
        balance = initial_capital
        position = 0
        entry_price = 0.0
        trades = []
        equity_curve = [initial_capital]
        
        for i in range(1, len(df)):
            current_price = df['price'].iloc[i]
            position_change = df['position'].iloc[i]
            
            if position != 0 and position_change != 0:
                if position == 1:
                    pnl = (current_price - entry_price) / entry_price * balance
                    balance += pnl
                    trades.append({
                        'entry': entry_price,
                        'exit': current_price,
                        'side': 'long',
                        'pnl': pnl,
                        'return_pct': (current_price - entry_price) / entry_price * 100
                    })
                elif position == -1:
                    pnl = (entry_price - current_price) / entry_price * balance
                    balance += pnl
                    trades.append({
                        'entry': entry_price,
                        'exit': current_price,
                        'side': 'short',
                        'pnl': pnl,
                        'return_pct': (entry_price - current_price) / entry_price * 100
                    })
                position = 0
            
            if position_change > 0:
                position = 1
                entry_price = current_price
            elif position_change < 0:
                position = -1
                entry_price = current_price
            
            if position == 1:
                floating_pnl = (current_price - entry_price) / entry_price * balance
                equity = balance + floating_pnl
            elif position == -1:
                floating_pnl = (entry_price - current_price) / entry_price * balance
                equity = balance + floating_pnl
            else:
                equity = balance
            
            equity_curve.append(equity)
        
        if position != 0:
            final_price = df['price'].iloc[-1]
            if position == 1:
                pnl = (final_price - entry_price) / entry_price * balance
                balance += pnl
                trades.append({
                    'entry': entry_price,
                    'exit': final_price,
                    'side': 'long',
                    'pnl': pnl,
                    'return_pct': (final_price - entry_price) / entry_price * 100
                })
            elif position == -1:
                pnl = (entry_price - final_price) / entry_price * balance
                balance += pnl
                trades.append({
                    'entry': entry_price,
                    'exit': final_price,
                    'side': 'short',
                    'pnl': pnl,
                    'return_pct': (entry_price - final_price) / entry_price * 100
                })
        
        return {
            'trades': trades,
            'equity_curve': equity_curve,
            'final_equity': equity,
            'total_return': (equity - initial_capital) / initial_capital * 100
        }


class RandomWalkBenchmark:
    """Random Walk Null Hypothesis Benchmark"""
    
    def backtest(self, prices: pd.Series, initial_capital: float = 10000.0, 
                 n_simulations: int = 1000) -> Dict:
        """Run random walk benchmark"""
        returns = prices.pct_change().dropna()
        mean_return = returns.mean()
        std_return = returns.std()
        
        simulations = []
        for _ in range(n_simulations):
            random_returns = np.random.normal(mean_return, std_return, len(returns))
            random_equity = initial_capital * (1 + random_returns).cumprod()
            simulations.append(random_equity[-1])
        
        final_equities = np.array(simulations)
        
        return {
            'simulations': simulations,
            'mean_final_equity': np.mean(final_equities),
            'std_final_equity': np.std(final_equities),
            'median_final_equity': np.median(final_equities),
            'p5_final_equity': np.percentile(final_equities, 5),
            'p95_final_equity': np.percentile(final_equities, 95),
            'mean_return_pct': (np.mean(final_equities) - initial_capital) / initial_capital * 100,
            'std_return_pct': (np.std(final_equities) / initial_capital) * 100
        }


class BacktestReport:
    """Generate comprehensive backtest reports"""
    
    def __init__(self, symbol: str, strategy_results: Dict, benchmark_results: Dict,
                 bs_results: Dict = None):
        self.symbol = symbol
        self.strategy_results = strategy_results
        self.benchmark_results = benchmark_results
        self.bs_results = bs_results
        
    def calculate_metrics(self, results: Dict) -> Dict:
        """Calculate performance metrics"""
        trades = pd.DataFrame(results['trades'])
        
        if len(trades) == 0:
            return {
                'total_trades': 0,
                'win_rate': 0,
                'avg_return': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0
            }
        
        winning_trades = trades[trades['pnl'] > 0]
        losing_trades = trades[trades['pnl'] < 0]
        
        total_trades = len(trades)
        win_rate = len(winning_trades) / total_trades if total_trades > 0 else 0
        avg_return = trades['return_pct'].mean()
        avg_win = winning_trades['return_pct'].mean() if len(winning_trades) > 0 else 0
        avg_loss = losing_trades['return_pct'].mean() if len(losing_trades) > 0 else 0
        
        equity_curve = np.array(results['equity_curve'])
        returns = np.diff(equity_curve) / equity_curve[:-1]
        
        sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
        
        running_max = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - running_max) / running_max
        max_drawdown = abs(drawdown.min()) * 100
        
        total_wins = winning_trades['pnl'].sum() if len(winning_trades) > 0 else 0
        total_losses = abs(losing_trades['pnl'].sum()) if len(losing_trades) > 0 else 1
        profit_factor = total_wins / total_losses if total_losses > 0 else 0
        
        return {
            'total_trades': total_trades,
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': win_rate * 100,
            'avg_return_pct': avg_return,
            'avg_win_pct': avg_win,
            'avg_loss_pct': avg_loss,
            'profit_factor': profit_factor,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown_pct': max_drawdown,
            'total_return_pct': results['total_return'],
            'final_equity': results['final_equity']
        }
    
    def generate_report(self, output_dir: str = 'reports'):
        """Generate comprehensive backtest report"""
        os.makedirs(output_dir, exist_ok=True)
        
        ema_metrics = self.calculate_metrics(self.strategy_results)
        
        report = {
            'symbol': self.symbol,
            'timestamp': datetime.now().isoformat(),
            'ema_strategy': ema_metrics,
            'random_walk_benchmark': {
                'mean_return_pct': self.benchmark_results['mean_return_pct'],
                'std_return_pct': self.benchmark_results['std_return_pct'],
                'median_final_equity': self.benchmark_results['median_final_equity'],
                'p5_final_equity': self.benchmark_results['p5_final_equity'],
                'p95_final_equity': self.benchmark_results['p95_final_equity']
            }
        }
        
        # Add Black-Scholes results if available
        if self.bs_results:
            bs_metrics = self.calculate_metrics(self.bs_results)
            report['black_scholes_strategy'] = bs_metrics
            report['comparison'] = {
                'ema_vs_bs_return': ema_metrics['total_return_pct'] - bs_metrics['total_return_pct'],
                'ema_vs_random_walk': ema_metrics['total_return_pct'] - self.benchmark_results['mean_return_pct'],
                'bs_vs_random_walk': bs_metrics['total_return_pct'] - self.benchmark_results['mean_return_pct']
            }
        else:
            report['comparison'] = {
                'ema_vs_random_walk': ema_metrics['total_return_pct'] - self.benchmark_results['mean_return_pct']
            }
        
        json_path = os.path.join(output_dir, f'{self.symbol}_report.json')
        with open(json_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        self._plot_results(output_dir, ema_metrics)
        self._print_summary(ema_metrics, report.get('comparison', {}))
        
        return report
    
    def _plot_results(self, output_dir: str, metrics: Dict):
        """Generate visualization plots"""
        n_plots = 3 if self.bs_results else 2
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'{self.symbol} - Backtest Report', fontsize=16)
        
        # Equity curves
        ema_equity = np.array(self.strategy_results['equity_curve'])
        axes[0, 0].plot(ema_equity, label='EMA Strategy', color='blue')
        
        if self.bs_results:
            bs_equity = np.array(self.bs_results['equity_curve'])
            axes[0, 0].plot(bs_equity, label='Black-Scholes Strategy', color='green')
        
        axes[0, 0].set_title('Equity Curves')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Equity ($)')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Drawdown
        running_max = np.maximum.accumulate(ema_equity)
        drawdown = (ema_equity - running_max) / running_max * 100
        axes[0, 1].fill_between(range(len(drawdown)), drawdown, 0, alpha=0.3, color='red')
        axes[0, 1].set_title('EMA Strategy Drawdown (%)')
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Drawdown %')
        axes[0, 1].grid(True)
        
        # Trade returns
        if len(self.strategy_results['trades']) > 0:
            trades_df = pd.DataFrame(self.strategy_results['trades'])
            axes[1, 0].hist(trades_df['return_pct'], bins=30, alpha=0.7, edgecolor='black')
            axes[1, 0].axvline(0, color='red', linestyle='--', label='Break Even')
            axes[1, 0].set_title('EMA Strategy Trade Returns')
            axes[1, 0].set_xlabel('Return %')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Strategy comparison
        strategy_return = metrics['total_return_pct']
        benchmark_mean = self.benchmark_results['mean_return_pct']
        benchmark_p5 = (self.benchmark_results['p5_final_equity'] - 10000) / 10000 * 100
        benchmark_p95 = (self.benchmark_results['p95_final_equity'] - 10000) / 10000 * 100
        
        comparison_data = [strategy_return, benchmark_mean, benchmark_p5, benchmark_p95]
        labels = ['EMA Strategy', 'Random Walk\n(Mean)', 'Random Walk\n(P5)', 'Random Walk\n(P95)']
        
        if self.bs_results:
            bs_metrics = self.calculate_metrics(self.bs_results)
            comparison_data.insert(1, bs_metrics['total_return_pct'])
            labels.insert(1, 'Black-Scholes\nStrategy')
        
        colors = ['blue', 'green', 'gray', 'lightblue', 'lightblue'][:len(comparison_data)]
        axes[1, 1].bar(labels, comparison_data, color=colors, alpha=0.7)
        axes[1, 1].axhline(0, color='black', linestyle='-', linewidth=0.5)
        axes[1, 1].set_title('Strategy Comparison')
        axes[1, 1].set_ylabel('Return %')
        axes[1, 1].tick_params(axis='x', rotation=15)
        axes[1, 1].grid(True, axis='y')
        
        plt.tight_layout()
        plot_path = os.path.join(output_dir, f'{self.symbol}_report.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _print_summary(self, metrics: Dict, comparison: Dict):
        """Print summary to console"""
        print(f"\n{'='*60}")
        print(f"{self.symbol} - Backtest Report")
        print(f"{'='*60}")
        print(f"\nEMA Strategy Performance:")
        print(f"  Total Return: {metrics['total_return_pct']:.2f}%")
        print(f"  Total Trades: {metrics['total_trades']}")
        print(f"  Win Rate: {metrics['win_rate']:.2f}%")
        print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"  Max Drawdown: {metrics['max_drawdown_pct']:.2f}%")
        
        if self.bs_results:
            bs_metrics = self.calculate_metrics(self.bs_results)
            print(f"\nBlack-Scholes Strategy Performance:")
            print(f"  Total Return: {bs_metrics['total_return_pct']:.2f}%")
            print(f"  Total Trades: {bs_metrics['total_trades']}")
            print(f"  Win Rate: {bs_metrics['win_rate']:.2f}%")
            print(f"  Sharpe Ratio: {bs_metrics['sharpe_ratio']:.2f}")
        
        print(f"\nRandom Walk Benchmark:")
        print(f"  Mean Return: {self.benchmark_results['mean_return_pct']:.2f}%")
        print(f"  5th Percentile: {(self.benchmark_results['p5_final_equity'] - 10000) / 10000 * 100:.2f}%")
        print(f"  95th Percentile: {(self.benchmark_results['p95_final_equity'] - 10000) / 10000 * 100:.2f}%")
        print(f"{'='*60}\n")


def load_price_data(file_path: str) -> pd.Series:
    """Load price data from CSV file"""
    df = pd.read_csv(file_path)
    
    price_col = None
    for col in ['close', 'Close', 'price', 'Price', 'bid', 'Bid']:
        if col in df.columns:
            price_col = col
            break
    
    if price_col is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            price_col = numeric_cols[0]
        else:
            raise ValueError("No price column found in data")
    
    if 'date' in df.columns or 'Date' in df.columns:
        date_col = 'date' if 'date' in df.columns else 'Date'
        df[date_col] = pd.to_datetime(df[date_col], utc=True)
        df = df.set_index(date_col)
    
    return df[price_col]


def run_backtest(symbol: str, data_path: str, fast_period: int = 12, 
                 slow_period: int = 26, initial_capital: float = 10000.0,
                 include_bs: bool = True):
    """Run complete backtest for a symbol"""
    print(f"\nRunning backtest for {symbol}...")
    
    if not os.path.exists(data_path):
        print(f"Warning: Data file not found: {data_path}")
        dates = pd.date_range(start='2023-01-01', end='2024-01-01', freq='D')
        prices = 2000 + np.cumsum(np.random.randn(len(dates)) * 10)
        prices = pd.Series(prices, index=dates)
    else:
        prices = load_price_data(data_path)
    
    # EMA Strategy
    strategy = EMACrossoverStrategy(fast_period=fast_period, slow_period=slow_period)
    strategy_results = strategy.backtest(prices, initial_capital)
    
    # Random Walk Benchmark
    benchmark = RandomWalkBenchmark()
    benchmark_results = benchmark.backtest(prices, initial_capital)
    
    # Black-Scholes Strategy
    bs_results = None
    if include_bs:
        bs_strategy = BlackScholesStrategy(risk_free_rate=0.05, volatility_window=20)
        bs_results = bs_strategy.backtest(prices, initial_capital)
    
    # Generate report
    report = BacktestReport(symbol, strategy_results, benchmark_results, bs_results)
    report.generate_report()
    
    return report


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='EMA Crossover Backtest with Black-Scholes')
    parser.add_argument('--symbol', type=str, default='all',
                       choices=['all', 'XAUUSD', 'XAGUSD', 'OIL'],
                       help='Symbol to backtest')
    parser.add_argument('--fast', type=int, default=12, help='Fast EMA period')
    parser.add_argument('--slow', type=int, default=26, help='Slow EMA period')
    parser.add_argument('--data-dir', type=str, default='data/historical',
                       help='Directory containing historical data')
    parser.add_argument('--no-bs', action='store_true',
                       help='Exclude Black-Scholes strategy')
    
    args = parser.parse_args()
    
    symbols = {
        'XAUUSD': 'Gold (XAUUSD)',
        'XAGUSD': 'Silver (XAGUSD)',
        'OIL': 'Crude Oil'
    }
    
    if args.symbol == 'all':
        for symbol_key, symbol_name in symbols.items():
            data_path = os.path.join(args.data_dir, f'{symbol_key}.csv')
            run_backtest(symbol_name, data_path, args.fast, args.slow, include_bs=not args.no_bs)
    else:
        symbol_name = symbols.get(args.symbol, args.symbol)
        data_path = os.path.join(args.data_dir, f'{args.symbol}.csv')
        run_backtest(symbol_name, data_path, args.fast, args.slow, include_bs=not args.no_bs)

