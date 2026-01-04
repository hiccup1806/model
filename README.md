# EMA Crossover Backtesting System with Black-Scholes Model

A comprehensive backtesting system comparing EMA crossover strategy against Black-Scholes option pricing model and random walk benchmark.

## Features

- **EMA Crossover Strategy**: Fast and slow EMA crossover signals
- **Black-Scholes Model**: Option pricing and volatility-based trading strategy
- **Random Walk Benchmark**: Null hypothesis testing
- **Multi-Asset Support**: Gold (XAUUSD), Silver (XAGUSD), Oil
- **Comprehensive Reports**: JSON reports + visualizations comparing all strategies

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Download Historical Data

```bash
# Download all symbols (Gold, Silver, Oil)
python download_data.py --symbol all --period 2y

# Or download individual symbols
python download_data.py --symbol XAUUSD --period 2y
```

Available periods: `1d`, `5d`, `1mo`, `3mo`, `6mo`, `1y`, `2y`, `5y`, `10y`, `ytd`, `max`

### 2. Run Backtest

```bash
# Run backtest for all assets (includes Black-Scholes)
python backtest.py --symbol all

# Run for specific asset
python backtest.py --symbol XAUUSD

# Exclude Black-Scholes strategy
python backtest.py --symbol XAUUSD --no-bs
```

### 3. Customize Parameters

```bash
# Custom EMA periods
python backtest.py --symbol XAUUSD --fast 10 --slow 20
```

## Components

### EMA Crossover Strategy

- **Fast EMA**: 12 periods (default)
- **Slow EMA**: 26 periods (default)
- **Signals**: Buy when fast EMA crosses above slow EMA, sell when below
- **Position**: Always in market (long or short)

### Black-Scholes Model

The Black-Scholes implementation includes:

- **Option Pricing**: European call and put option prices
- **Greeks**: Delta, Gamma, Vega, Theta
- **Implied Volatility**: Calculate IV from market prices
- **Historical Volatility**: Calculate from price series
- **Trading Strategy**: Volatility-based option trading strategy

**Black-Scholes Strategy**:
- Buys calls when volatility is low (below median)
- Sells calls when volatility is high or profit target reached
- Uses ATM (at-the-money) options
- 30-day expiration

### Random Walk Benchmark

- Uses same mean and standard deviation as actual returns
- 1000 Monte Carlo simulations
- Statistical comparison (mean, median, percentiles)

## Output

Reports are generated in `reports/` directory:

- `{SYMBOL}_report.json`: Detailed metrics and comparison
- `{SYMBOL}_report.png`: Visualizations showing:
  - Equity curves (EMA vs Black-Scholes)
  - Drawdown analysis
  - Trade returns distribution
  - Strategy comparison

## Metrics

Each strategy reports:

- **Total Return**: Percentage return
- **Total Trades**: Number of trades executed
- **Win Rate**: Percentage of winning trades
- **Sharpe Ratio**: Risk-adjusted return
- **Max Drawdown**: Maximum peak-to-trough decline
- **Profit Factor**: Ratio of gross profit to gross loss
- **Average Return**: Average return per trade

## Black-Scholes Functions

The `black_scholes.py` module provides:

```python
from black_scholes import BlackScholes

# Option pricing
call_price = BlackScholes.call_price(S, K, T, r, sigma)
put_price = BlackScholes.put_price(S, K, T, r, sigma)

# Greeks
delta = BlackScholes.delta_call(S, K, T, r, sigma)
gamma = BlackScholes.gamma(S, K, T, r, sigma)
vega = BlackScholes.vega(S, K, T, r, sigma)
theta = BlackScholes.theta_call(S, K, T, r, sigma)

# Implied volatility
iv = BlackScholes.implied_volatility(option_price, S, K, T, r, 'call')

# Historical volatility
vol = BlackScholes.calculate_historical_volatility(prices, window=20)
```

## Example Usage

```python
from black_scholes import BlackScholes

# Calculate call option price
S = 2000.0  # Current price
K = 2000.0  # Strike price
T = 0.25    # 3 months to expiration
r = 0.05    # 5% risk-free rate
sigma = 0.20  # 20% volatility

call_price = BlackScholes.call_price(S, K, T, r, sigma)
print(f"Call option price: ${call_price:.2f}")

# Calculate delta
delta = BlackScholes.delta_call(S, K, T, r, sigma)
print(f"Delta: {delta:.4f}")
```

## File Structure

```
algo/
├── backtest.py           # Main backtesting script
├── black_scholes.py      # Black-Scholes model implementation
├── download_data.py      # Data downloader from Yahoo Finance
├── requirements.txt      # Python dependencies
├── data/
│   └── historical/       # Historical price data (CSV)
└── reports/              # Generated backtest reports
```

## Strategy Comparison

The system compares three approaches:

1. **EMA Crossover**: Technical analysis based on moving averages
2. **Black-Scholes**: Options-based strategy using volatility
3. **Random Walk**: Null hypothesis benchmark

Reports show which strategy performs best and statistical significance.

## Notes

- Black-Scholes assumes:
  - Constant volatility
  - Risk-free rate
  - Log-normal price distribution
  - No dividends (for commodities)
  
- The Black-Scholes strategy is simplified for demonstration
- Real option trading requires more sophisticated risk management
- Historical volatility is calculated using rolling window

## License

This is a trading system implementation. Use at your own risk. Trading involves substantial risk of loss.

