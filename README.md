# Stock Scanner

Interactive stock scanner with multi-anchor VWAP, volume analysis, order-flow proxies, and a simple backtest.

## Features
- Multiple Anchored VWAPs
- Volume metrics and order-flow proxies (buy pressure, estimated delta)
- Buy/Sell signals
- **Backtest module**: historical win rate for the signal logic on any ticker
- Filters, results table, and multi-AVWAP charts

## Setup
```bash
pip install -r requirements.txt
streamlit run stock_scanner.py
```

## Notes
- Order flow values are directional volume proxies, not real bid/ask data.
- Backtest includes optional slippage and commission costs.
- Data from Yahoo Finance. Not financial advice.
