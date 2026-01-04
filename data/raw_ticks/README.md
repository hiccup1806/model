# Historical Tick Data

Place your historical price data CSV files here.

## Format

CSV files should have the following columns:

```csv
timestamp,bid,ask,spread
2024-01-01 00:00:00,2000.10,2000.40,0.30
2024-01-01 00:00:01,2000.11,2000.41,0.30
```

### Column Descriptions

- `timestamp`: ISO format datetime (YYYY-MM-DD HH:MM:SS or with microseconds)
- `bid`: Bid price
- `ask`: Ask price
- `spread`: Spread (optional, will be calculated as ask - bid if missing)

## Data Sources

You can obtain historical data from:

1. **MT4 History Center**: Export historical data
2. **Broker API**: Download tick data via API
3. **Third-party providers**: Historical data services
4. **MT4 Price Feed EA**: Run in "save mode" to export to CSV

## File Naming

Suggested naming convention:
- `XAUUSD_ticks_2024-01.csv` (monthly)
- `XAUUSD_ticks_2024Q1.csv` (quarterly)
- `XAUUSD_M1_2024-01.csv` (M1 bars)

## Notes

- Ensure timestamps are in chronological order
- Remove any duplicate ticks
- Handle missing data appropriately
- Verify data quality before backtesting



