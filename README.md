# Gold (XAU/USD) Trading & Risk-Management Agent

An automated trading and risk-management agent built with Python and MetaTrader 5 for the Rysera STEM AI Explorer final project.

## Features
- **Market Regime AI (`regime_ai.py`)**: Classifies market regimes (`RANGE`, `TREND`, `SPIKE`) using scikit-learn `RandomForestClassifier`.
- **Multi-Factor Strategy (`strategy.py`, `indicators_patterns.py`)**: Combines M1/M15/H4 bias, BOS/CHoCH, Order Blocks, Fibonacci OTE zones, RSI/Divergence, and chart patterns.
- **News & Volatility Guard (`news_engine.py`)**: Filters high-impact news windows and spread spikes.
- **Risk & Execution (`execution.py`)**: Tiered lot sizing, break-even, profit-lock trailing, daily loss guard, and daily target guard.
- **Trade Journaling (`trade_journal.py`)**: Logs opened and closed trades to `trade_log.txt`.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Open MetaTrader 5 demo terminal and enable **Algo Trading**.
3. Run: `py -3.14 xm_bot.py`
