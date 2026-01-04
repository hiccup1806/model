#!/usr/bin/env python3
"""
Black-Scholes Model Implementation
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Tuple


class BlackScholes:
    """Black-Scholes option pricing model"""
    
    @staticmethod
    def d1_d2(S: float, K: float, T: float, r: float, sigma: float) -> Tuple[float, float]:
        """
        Calculate d1 and d2 for Black-Scholes formula
        
        Parameters:
        S: Current stock price
        K: Strike price
        T: Time to expiration (in years)
        r: Risk-free interest rate
        sigma: Volatility (annualized)
        """
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return d1, d2
    
    @staticmethod
    def call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate European call option price"""
        if T <= 0:
            return max(S - K, 0)
        
        d1, d2 = BlackScholes.d1_d2(S, K, T, r, sigma)
        call = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return call
    
    @staticmethod
    def put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate European put option price"""
        if T <= 0:
            return max(K - S, 0)
        
        d1, d2 = BlackScholes.d1_d2(S, K, T, r, sigma)
        put = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        return put
    
    @staticmethod
    def delta_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate call option delta (price sensitivity)"""
        if T <= 0:
            return 1.0 if S > K else 0.0
        
        d1, _ = BlackScholes.d1_d2(S, K, T, r, sigma)
        return norm.cdf(d1)
    
    @staticmethod
    def delta_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate put option delta"""
        if T <= 0:
            return -1.0 if S < K else 0.0
        
        d1, _ = BlackScholes.d1_d2(S, K, T, r, sigma)
        return -norm.cdf(-d1)
    
    @staticmethod
    def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate option gamma (delta sensitivity)"""
        if T <= 0:
            return 0.0
        
        d1, _ = BlackScholes.d1_d2(S, K, T, r, sigma)
        return norm.pdf(d1) / (S * sigma * np.sqrt(T))
    
    @staticmethod
    def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate option vega (volatility sensitivity)"""
        if T <= 0:
            return 0.0
        
        d1, _ = BlackScholes.d1_d2(S, K, T, r, sigma)
        return S * norm.pdf(d1) * np.sqrt(T) / 100  # Divided by 100 for 1% change
    
    @staticmethod
    def theta_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate call option theta (time decay)"""
        if T <= 0:
            return 0.0
        
        d1, d2 = BlackScholes.d1_d2(S, K, T, r, sigma)
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) 
                 - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365  # Per day
        return theta
    
    @staticmethod
    def implied_volatility(option_price: float, S: float, K: float, 
                          T: float, r: float, option_type: str = 'call',
                          max_iter: int = 100, tolerance: float = 1e-6) -> float:
        """
        Calculate implied volatility using Newton-Raphson method
        
        Parameters:
        option_price: Market price of the option
        S: Current stock price
        K: Strike price
        T: Time to expiration
        r: Risk-free rate
        option_type: 'call' or 'put'
        """
        # Initial guess
        sigma = 0.2
        
        for _ in range(max_iter):
            if option_type.lower() == 'call':
                price = BlackScholes.call_price(S, K, T, r, sigma)
                vega_val = BlackScholes.vega(S, K, T, r, sigma) * 100  # Convert back
            else:
                price = BlackScholes.put_price(S, K, T, r, sigma)
                vega_val = BlackScholes.vega(S, K, T, r, sigma) * 100
            
            if abs(price - option_price) < tolerance:
                return sigma
            
            if vega_val == 0:
                break
            
            # Newton-Raphson update
            sigma = sigma - (price - option_price) / vega_val
            
            # Keep sigma in reasonable bounds
            sigma = max(0.001, min(5.0, sigma))
        
        return sigma
    
    @staticmethod
    def calculate_historical_volatility(prices: np.ndarray, window: int = 20, 
                                        annualization_factor: int = 252) -> float:
        """
        Calculate historical volatility from price series
        
        Parameters:
        prices: Array of prices
        window: Number of periods for calculation
        annualization_factor: Days per year (252 for daily, 52 for weekly, etc.)
        """
        if len(prices) < window + 1:
            return 0.0
        
        returns = np.diff(prices[-window-1:]) / prices[-window-1:-1]
        volatility = np.std(returns) * np.sqrt(annualization_factor)
        return volatility


class BlackScholesStrategy:
    """Trading strategy based on Black-Scholes model"""
    
    def __init__(self, risk_free_rate: float = 0.05, volatility_window: int = 20):
        self.risk_free_rate = risk_free_rate
        self.volatility_window = volatility_window
        self.trades = []
        
    def calculate_volatility(self, prices: np.ndarray) -> float:
        """Calculate historical volatility"""
        return BlackScholes.calculate_historical_volatility(
            prices, window=self.volatility_window
        )
    
    def backtest(self, prices: pd.Series, initial_capital: float = 10000.0,
                 strike_atm: bool = True, option_expiry_days: int = 30) -> dict:
        """
        Backtest strategy using Black-Scholes option pricing
        
        Strategy: Buy calls when implied volatility is low, sell when high
        """
        prices_array = prices.values
        dates = prices.index if hasattr(prices, 'index') else range(len(prices))
        
        equity = initial_capital
        balance = initial_capital
        position = 0  # 0 = flat, 1 = long call, -1 = short call
        entry_price = 0.0
        entry_vol = 0.0
        entry_option_price = 0.0
        entry_strike = 0.0
        trades = []
        equity_curve = [initial_capital]
        
        for i in range(self.volatility_window + 1, len(prices_array)):
            current_price = prices_array[i]
            historical_prices = prices_array[:i+1]
            
            # Calculate historical volatility
            vol = self.calculate_volatility(historical_prices)
            
            if vol == 0:
                equity_curve.append(equity)
                continue
            
            # Use current price as strike (ATM options)
            strike = current_price if strike_atm else prices_array[i-option_expiry_days] if i >= option_expiry_days else current_price
            
            # Time to expiration (in years) - decreases as we approach expiration
            days_elapsed = 0 if position == 0 else (i - (len(prices_array) - len(equity_curve)))
            T = max(0.01, (option_expiry_days - days_elapsed) / 252.0)
            
            # Simple strategy: Buy when volatility is low, sell when high
            vol_percentile = np.percentile(
                [self.calculate_volatility(historical_prices[:j+1]) 
                 for j in range(max(0, i-50), i)],
                50
            ) if i > 50 else vol
            
            # Trading signal based on volatility
            if position == 0:
                # Buy call if volatility is below median
                if vol < vol_percentile * 0.8:
                    position = 1
                    entry_price = current_price
                    entry_vol = vol
                    entry_strike = strike
                    
                    # Calculate entry option price
                    entry_T = option_expiry_days / 252.0
                    entry_option_price = BlackScholes.call_price(
                        entry_price, entry_strike, entry_T, self.risk_free_rate, entry_vol
                    )
                    
                    # Cost of option
                    balance -= entry_option_price
            elif position == 1:
                # Calculate time remaining for the option
                days_elapsed = len(equity_curve) - 1  # Approximate days since entry
                remaining_T = max(0.01, (option_expiry_days - days_elapsed) / 252.0)
                
                # Sell call if volatility is high or profit target reached
                if vol > vol_percentile * 1.2 or (current_price - entry_price) / entry_price > 0.05 or remaining_T < 0.02:
                    # Option value at exit
                    exit_vol = vol
                    exit_call_price = BlackScholes.call_price(
                        current_price, entry_strike, remaining_T, self.risk_free_rate, exit_vol
                    )
                    
                    # PnL (option price change)
                    pnl = exit_call_price - entry_option_price
                    balance += exit_call_price
                    
                    trades.append({
                        'entry': entry_price,
                        'exit': current_price,
                        'entry_vol': entry_vol,
                        'exit_vol': exit_vol,
                        'pnl': pnl,
                        'return_pct': (pnl / entry_option_price) * 100 if entry_option_price > 0 else 0
                    })
                    
                    position = 0
                    entry_option_price = 0.0
            
            # Update equity
            if position == 1:
                # Calculate time remaining
                days_elapsed = len(equity_curve) - 1
                remaining_T = max(0.01, (option_expiry_days - days_elapsed) / 252.0)
                
                # Current option value using current price and volatility
                current_option_value = BlackScholes.call_price(
                    current_price, entry_strike, remaining_T, self.risk_free_rate, vol
                )
                equity = balance + current_option_value
            else:
                equity = balance
            
            equity_curve.append(equity)
        
        # Close final position
        if position == 1:
            final_price = prices_array[-1]
            final_vol = self.calculate_volatility(prices_array)
            final_T = 0.01  # Near expiration
            final_option_value = BlackScholes.call_price(
                final_price, entry_strike, final_T, self.risk_free_rate, final_vol
            )
            balance += final_option_value
            equity = balance
            
            trades.append({
                'entry': entry_price,
                'exit': final_price,
                'entry_vol': entry_vol,
                'exit_vol': final_vol,
                'pnl': final_option_value - entry_option_price,
                'return_pct': ((final_option_value - entry_option_price) / entry_option_price) * 100 if entry_option_price > 0 else 0
            })
        
        return {
            'trades': trades,
            'equity_curve': equity_curve,
            'final_equity': equity,
            'total_return': (equity - initial_capital) / initial_capital * 100
        }

