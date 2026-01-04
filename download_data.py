#!/usr/bin/env python3
"""
Download historical price data from Yahoo Finance
"""

import yfinance as yf
import pandas as pd
import os
from datetime import datetime, timedelta


SYMBOL_MAPPINGS = {
    'XAUUSD': 'GC=F',
    'XAGUSD': 'SI=F',
    'OIL': 'CL=F'
}

ALTERNATIVE_TICKERS = {
    'XAUUSD': ['GLD', 'GC=F'],
    'XAGUSD': ['SLV', 'SI=F'],
    'OIL': ['USO', 'CL=F']
}


def download_symbol(symbol: str, period: str = '2y', output_dir: str = 'data/historical'):
    """Download historical data for a symbol"""
    os.makedirs(output_dir, exist_ok=True)
    
    yf_ticker = SYMBOL_MAPPINGS.get(symbol, symbol)
    
    print(f"\nDownloading {symbol} ({yf_ticker})...")
    
    try:
        ticker = yf.Ticker(yf_ticker)
        df = ticker.history(period=period)
        
        if df.empty:
            print(f"  {yf_ticker} returned no data, trying alternatives...")
            for alt_ticker in ALTERNATIVE_TICKERS.get(symbol, []):
                if alt_ticker == yf_ticker:
                    continue
                print(f"  Trying {alt_ticker}...")
                ticker = yf.Ticker(alt_ticker)
                df = ticker.history(period=period)
                if not df.empty:
                    yf_ticker = alt_ticker
                    break
        
        if df.empty:
            print(f"  ERROR: Could not download data for {symbol}")
            return False
        
        df = df.reset_index()
        
        if 'Close' in df.columns:
            price_col = 'Close'
        elif 'Adj Close' in df.columns:
            price_col = 'Adj Close'
        else:
            price_col = df.select_dtypes(include=['float64', 'int64']).columns[0]
        
        output_df = pd.DataFrame({
            'date': df['Date'] if 'Date' in df.columns else df.index,
            'close': df[price_col]
        })
        
        output_path = os.path.join(output_dir, f'{symbol}.csv')
        output_df.to_csv(output_path, index=False)
        
        print(f"  ✓ Downloaded {len(df)} data points")
        print(f"  ✓ Date range: {output_df['date'].min()} to {output_df['date'].max()}")
        print(f"  ✓ Saved to: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"  ERROR downloading {symbol}: {e}")
        return False


def download_all(period: str = '2y', output_dir: str = 'data/historical'):
    """Download data for all symbols"""
    print("="*60)
    print("Downloading Historical Data from Yahoo Finance")
    print("="*60)
    
    results = {}
    for symbol in SYMBOL_MAPPINGS.keys():
        results[symbol] = download_symbol(symbol, period, output_dir)
    
    print("\n" + "="*60)
    print("Download Summary")
    print("="*60)
    for symbol, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"  {symbol}: {status}")
    
    return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Download historical data from Yahoo Finance')
    parser.add_argument('--symbol', type=str, default='all',
                       choices=['all', 'XAUUSD', 'XAGUSD', 'OIL'],
                       help='Symbol to download')
    parser.add_argument('--period', type=str, default='2y',
                       choices=['1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max'],
                       help='Time period for data')
    parser.add_argument('--output-dir', type=str, default='data/historical',
                       help='Output directory')
    
    args = parser.parse_args()
    
    if args.symbol == 'all':
        download_all(args.period, args.output_dir)
    else:
        download_symbol(args.symbol, args.period, args.output_dir)

