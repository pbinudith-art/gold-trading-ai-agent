import numpy as np
import pandas as pd


def add_indicators(df: pd.DataFrame, fast_ema: int = 9, slow_ema: int = 21, rsi_period: int = 14) -> pd.DataFrame:
    df = df.copy()
    df["ema_fast"] = df["close"].ewm(span=fast_ema, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=slow_ema, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / rsi_period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / rsi_period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi"] = df["rsi"].fillna(50.0)
    return df


def detect_engulfing(df: pd.DataFrame) -> pd.Series:
    patterns = pd.Series(0, index=df.index, dtype=int)
    if len(df) < 2:
        return patterns

    prev_open = df["open"].shift(1)
    prev_close = df["close"].shift(1)
    curr_open = df["open"]
    curr_close = df["close"]

    bullish = (
        (prev_close < prev_open)
        & (curr_close > curr_open)
        & (curr_open <= prev_close)
        & (curr_close >= prev_open)
    )
    bearish = (
        (prev_close > prev_open)
        & (curr_close < curr_open)
        & (curr_open >= prev_close)
        & (curr_close <= prev_open)
    )

    patterns[bullish] = 1
    patterns[bearish] = -1
    return patterns


def detect_pinbar_rejection(df: pd.DataFrame) -> int:
    """1 = Bullish wick rejection (long lower wick), -1 = Bearish wick rejection (long upper wick), 0 = None"""
    if len(df) < 1:
        return 0
    last = df.iloc[-1]
    o, h, l, c = float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"])
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    total_range = h - l
    if total_range <= 0:
        return 0

    if lower_wick >= max(body * 1.5, total_range * 0.45) and upper_wick <= total_range * 0.25:
        return 1
    if upper_wick >= max(body * 1.5, total_range * 0.45) and lower_wick <= total_range * 0.25:
        return -1
    return 0


def detect_channel_breakout(df: pd.DataFrame, window: int = 25) -> int:
    """1 = Bullish channel/trendline breakout, -1 = Bearish channel/trendline breakout, 0 = None"""
    if len(df) < window + 2:
        return 0

    hist = df.iloc[-(window + 1) : -1]
    last_close = float(df.iloc[-1]["close"])
    prev_close = float(df.iloc[-2]["close"])

    x = np.arange(len(hist))
    highs = hist["high"].values.astype(float)
    lows = hist["low"].values.astype(float)

    slope_h, intercept_h = np.polyfit(x, highs, 1)
    slope_l, intercept_l = np.polyfit(x, lows, 1)

    upper_line_now = slope_h * len(hist) + intercept_h
    lower_line_now = slope_l * len(hist) + intercept_l

    if last_close > upper_line_now and prev_close <= upper_line_now:
        return 1
    if last_close < lower_line_now and prev_close >= lower_line_now:
        return -1
    return 0


def detect_double_top_bottom(df: pd.DataFrame, window: int = 30, tolerance_pct: float = 0.0012) -> int:
    """1 = Double Bottom neckline break (BUY), -1 = Double Top neckline break (SELL), 0 = None"""
    if len(df) < window + 2:
        return 0

    sub = df.iloc[-(window + 1) : -1].reset_index(drop=True)
    last_close = float(df.iloc[-1]["close"])
    mid = len(sub) // 2
    if mid < 3:
        return 0

    first_half = sub.iloc[:mid]
    second_half = sub.iloc[mid:]

    # Double Bottom check
    low1_pos = int(np.argmin(first_half["low"].values.astype(float)))
    low2_pos = mid + int(np.argmin(second_half["low"].values.astype(float)))
    low1 = float(first_half.iloc[low1_pos]["low"])
    low2 = float(second_half.iloc[low2_pos - mid]["low"])
    if low1 > 0 and abs(low1 - low2) / low1 <= tolerance_pct:
        start_pos, end_pos = min(low1_pos, low2_pos), max(low1_pos, low2_pos)
        between = sub.iloc[start_pos : end_pos + 1]
        if len(between) >= 2:
            neckline = float(between["high"].max())
            if last_close > neckline:
                return 1

    # Double Top check
    high1_pos = int(np.argmax(first_half["high"].values.astype(float)))
    high2_pos = mid + int(np.argmax(second_half["high"].values.astype(float)))
    high1 = float(first_half.iloc[high1_pos]["high"])
    high2 = float(second_half.iloc[high2_pos - mid]["high"])
    if high1 > 0 and abs(high1 - high2) / high1 <= tolerance_pct:
        start_pos, end_pos = min(high1_pos, high2_pos), max(high1_pos, high2_pos)
        between = sub.iloc[start_pos : end_pos + 1]
        if len(between) >= 2:
            neckline = float(between["low"].min())
            if last_close < neckline:
                return -1

    return 0


def get_swing_range(df: pd.DataFrame, lookback: int = 40) -> tuple[float, float]:
    recent = df.tail(lookback)
    return float(recent["low"].min()), float(recent["high"].max())


def fib_retracement_levels(swing_low: float, swing_high: float) -> dict[str, float]:
    diff = swing_high - swing_low
    return {
        "0.0": swing_high,
        "0.382": swing_high - 0.382 * diff,
        "0.5": swing_high - 0.5 * diff,
        "0.618": swing_high - 0.618 * diff,
        "0.786": swing_high - 0.786 * diff,
        "1.0": swing_low,
    }


def find_order_block(df: pd.DataFrame, direction: str, lookback: int = 35) -> tuple[float, float] | None:
    recent = df.tail(lookback).reset_index(drop=True)
    if len(recent) < 5:
        return None

    if direction == "bullish":
        for i in range(len(recent) - 3, 1, -1):
            c = recent.iloc[i]
            if c["close"] < c["open"]:  # bearish candle before impulsive move up
                subsequent_high = recent.iloc[i + 1 :]["close"].max()
                prior_high = recent.iloc[max(0, i - 5) : i]["high"].max()
                if subsequent_high > prior_high:
                    return (float(c["low"]), float(c["high"]))
    elif direction == "bearish":
        for i in range(len(recent) - 3, 1, -1):
            c = recent.iloc[i]
            if c["close"] > c["open"]:  # bullish candle before impulsive move down
                subsequent_low = recent.iloc[i + 1 :]["close"].min()
                prior_low = recent.iloc[max(0, i - 5) : i]["low"].min()
                if subsequent_low < prior_low:
                    return (float(c["low"]), float(c["high"]))
    return None