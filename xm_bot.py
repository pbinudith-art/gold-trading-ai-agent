import datetime
import inspect
import re
import time
import MetaTrader5 as mt5
import numpy as np
import pandas as pd

from execution import execute_trade, get_today_realized_pnl, manage_open_positions
from news_engine import FundamentalNewsEngine
from regime_ai import MarketRegimeAI
from strategy import evaluate_opportunity
from trade_journal import log_trade_opened, sync_closed_trades

MAGIC_NUMBER = 20261205


def fetch_rates_df(symbol: str, timeframe=mt5.TIMEFRAME_M1, bars: int = 160):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, bars)
    if rates is None or len(rates) == 0:
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df


def _has_open_position(symbol: str, magic_number: int = MAGIC_NUMBER) -> bool:
    positions = mt5.positions_get(symbol=symbol)
    if not positions:
        return False
    for pos in positions:
        if getattr(pos, "magic", None) == magic_number or getattr(pos, "symbol", "") == symbol:
            return True
    return False


def _extract_ticket_from_message(msg: str) -> int:
    match = re.search(r"ticket=(\d+)", msg)
    return int(match.group(1)) if match else 0


def _extract_lot_from_message(msg: str, default_lot: float = 0.01) -> float:
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*lot", msg, flags=re.IGNORECASE)
    return float(match.group(1)) if match else default_lot


def _extract_score_from_reason(reason: str) -> tuple[int, int]:
    match = re.search(r"\((\d+)\s*/\s*(\d+)\)", reason)
    if match:
        return int(match.group(1)), int(match.group(2))
    return 0, 0


def _choose_lot_by_confidence(
    reason: str,
    normal_lot: float = 0.01,
    high_sure_lot: float = 0.02,
    high_sure_min_score: int = 6,
) -> tuple[float, str]:
    score, total = _extract_score_from_reason(reason)
    if score >= high_sure_min_score:
        return high_sure_lot, f"HIGH-CONF ({score}/{total}) -> Lot {high_sure_lot:.2f}"
    return normal_lot, f"NORMAL ({score}/{total}) -> Lot {normal_lot:.2f}"


def _prepare_live_sl_tp(
    symbol: str,
    action: str,
    signal_entry: float,
    signal_sl: float,
    signal_tp: float,
    max_slippage_points: float = 5.0,
    max_spread_price: float = 0.65,
    min_tp_dist: float = 4.5,
    max_tp_dist: float = 6.5,
    min_rr: float = 1.25,
) -> tuple[bool, str, float, float, float]:
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return False, "No live tick available", signal_entry, signal_sl, signal_tp

    ask = float(tick.ask)
    bid = float(tick.bid)
    spread = round(ask - bid, 3)
    if spread > max_spread_price:
        return (
            False,
            f"Spread too wide ({spread:.2f} > {max_spread_price:.2f})",
            bid if action == "SELL" else ask,
            signal_sl,
            signal_tp,
        )

    live_price = ask if action == "BUY" else bid
    if live_price <= 0:
        return False, "Invalid live tick price", signal_entry, signal_sl, signal_tp

    slippage = abs(live_price - signal_entry)
    if slippage > max_slippage_points:
        return (
            False,
            f"Skipped late spike/slippage ({slippage:.2f} pts > {max_slippage_points:.2f} pts; signal={signal_entry:.2f}, live={live_price:.2f})",
            live_price,
            signal_sl,
            signal_tp,
        )

    orig_risk = abs(signal_entry - signal_sl)
    struct_reward = abs(signal_tp - signal_entry) if signal_tp > 0 else 0.0
    risk = max(2.6, min(4.6, round(orig_risk, 2)))

    if struct_reward >= min_tp_dist:
        reward = min(max_tp_dist, max(min_tp_dist, round(struct_reward, 2)))
    else:
        reward = min(max_tp_dist, max(min_tp_dist, round(max(struct_reward, risk * min_rr), 2)))

    if action == "BUY":
        adj_sl = round(live_price - risk, 2)
        adj_tp = round(live_price + reward, 2)
        if adj_sl >= live_price or adj_tp <= live_price:
            return False, f"Invalid live BUY levels (live={live_price:.2f}, sl={adj_sl:.2f}, tp={adj_tp:.2f})", live_price, adj_sl, adj_tp
        return True, "", live_price, adj_sl, adj_tp

    if action == "SELL":
        adj_sl = round(live_price + risk, 2)
        adj_tp = round(live_price - reward, 2)
        if adj_sl <= live_price or adj_tp >= live_price:
            return False, f"Invalid live SELL levels (live={live_price:.2f}, sl={adj_sl:.2f}, tp={adj_tp:.2f})", live_price, adj_sl, adj_tp
        return True, "", live_price, adj_sl, adj_tp

    return False, f"Unsupported action {action}", live_price, signal_sl, signal_tp


def _get_trend_bias(df: pd.DataFrame | None) -> int:
    if df is None or len(df) < 25:
        return 0
    closed = df.iloc[:-1].copy() if len(df) > 26 else df.copy()
    closes = closed["close"].astype(float)
    ema20 = closes.ewm(span=20, adjust=False).mean()
    ema50 = closes.ewm(span=50, adjust=False).mean()

    last_close = float(closes.iloc[-1])
    last_ema20 = float(ema20.iloc[-1])
    last_ema50 = float(ema50.iloc[-1])

    if last_close > last_ema20 and last_ema20 >= last_ema50:
        return 1
    if last_close < last_ema20 and last_ema20 <= last_ema50:
        return -1
    return 0


def _compute_rsi_series(closes: pd.Series, period: int = 14) -> pd.Series:
    delta = closes.astype(float).diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def _compute_rsi(closes: pd.Series, period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    val = float(_compute_rsi_series(closes, period=period).iloc[-1])
    return 50.0 if np.isnan(val) else val


def _detect_rsi_divergence(df_closed: pd.DataFrame, period: int = 14, lookback: int = 24) -> int:
    if len(df_closed) < period + lookback:
        return 0

    closes = df_closed["close"].astype(float)
    rsi = _compute_rsi_series(closes, period=period)

    p_win = closes.iloc[-lookback:].to_numpy()
    r_win = rsi.iloc[-lookback:].to_numpy()

    half = lookback // 2
    p_prev_low, p_last_low = float(np.min(p_win[:half])), float(np.min(p_win[half:]))
    r_prev_low, r_last_low = float(np.min(r_win[:half])), float(np.min(r_win[half:]))
    if p_last_low < p_prev_low and r_last_low > (r_prev_low + 2.0):
        return 1

    p_prev_high, p_last_high = float(np.max(p_win[:half])), float(np.max(p_win[half:]))
    r_prev_high, r_last_high = float(np.max(r_win[:half])), float(np.max(r_win[half:]))
    if p_last_high > p_prev_high and r_last_high < (r_prev_high - 2.0):
        return -1

    return 0


def _compute_fib_ote_zone(df_closed: pd.DataFrame, direction: str, lookback: int = 40) -> tuple[bool, str]:
    sub = df_closed.tail(lookback)
    if len(sub) < 15:
        return False, "Fib:NA"

    swing_high = float(sub["high"].astype(float).max())
    swing_low = float(sub["low"].astype(float).min())
    rng = swing_high - swing_low
    if rng < 3.0:
        return False, "Fib:Flat"

    price = float(sub["close"].astype(float).iloc[-1])

    if direction == "SELL":
        fib_50 = swing_low + 0.50 * rng
        fib_786 = swing_low + 0.786 * rng
        in_zone = fib_50 <= price <= (fib_786 + 0.6)
        return in_zone, f"FibSELL({'IN' if in_zone else 'OUT'})"

    if direction == "BUY":
        fib_50 = swing_high - 0.50 * rng
        fib_786 = swing_high - 0.786 * rng
        in_zone = (fib_786 - 0.6) <= price <= fib_50
        return in_zone, f"FibBUY({'IN' if in_zone else 'OUT'})"

    return False, "Fib:NA"


def _detect_order_block_alignment(df_closed: pd.DataFrame, direction: str, lookback: int = 30) -> tuple[bool, str]:
    sub = df_closed.tail(lookback).reset_index(drop=True)
    if len(sub) < 8:
        return False, "OB:NA"

    price = float(sub["close"].astype(float).iloc[-1])
    tolerance = 1.6

    if direction == "SELL":
        for i in range(len(sub) - 3, 0, -1):
            o = float(sub["open"].iloc[i])
            c = float(sub["close"].iloc[i])
            h = float(sub["high"].iloc[i])
            next_o = float(sub["open"].iloc[i + 1])
            next_c = float(sub["close"].iloc[i + 1])
            if c > o and (next_o - next_c) >= 1.2:
                if abs(price - h) <= tolerance or (float(sub["low"].iloc[i]) <= price <= h + tolerance):
                    return True, f"BearOB@{h:.2f}"
        return False, "OB:None"

    if direction == "BUY":
        for i in range(len(sub) - 3, 0, -1):
            o = float(sub["open"].iloc[i])
            c = float(sub["close"].iloc[i])
            h = float(sub["high"].iloc[i])
            l = float(sub["low"].iloc[i])
            next_o = float(sub["open"].iloc[i + 1])
            next_c = float(sub["close"].iloc[i + 1])
            if c < o and (next_c - next_o) >= 1.2:
                if abs(price - l) <= tolerance or (l - tolerance <= price <= h):
                    return True, f"BullOB@{l:.2f}"
        return False, "OB:None"

    return False, "OB:NA"


def _detect_bos_choch(df_closed: pd.DataFrame, lookback: int = 40) -> tuple[int, int, str]:
    sub = df_closed.tail(lookback).reset_index(drop=True)
    if len(sub) < 16:
        return 0, 0, "Struct:NA"

    highs = sub["high"].astype(float).to_numpy()
    lows = sub["low"].astype(float).to_numpy()
    closes = sub["close"].astype(float).to_numpy()

    piv_h = [i for i in range(2, len(sub) - 2) if highs[i] > highs[i - 1] and highs[i] > highs[i + 1]]
    piv_l = [i for i in range(2, len(sub) - 2) if lows[i] < lows[i - 1] and lows[i] < lows[i + 1]]

    bos_dir = 0
    choch_dir = 0
    tags = []

    price = float(closes[-1])
    prev_close = float(closes[-2])

    if len(piv_h) >= 2:
        last_h = highs[piv_h[-1]]
        prev_h = highs[piv_h[-2]]
        if prev_close <= last_h and price > last_h:
            if last_h > prev_h:
                bos_dir = 1
                tags.append("BOS_UP")
            else:
                choch_dir = 1
                tags.append("CHoCH_UP")

    if len(piv_l) >= 2:
        last_l = lows[piv_l[-1]]
        prev_l = lows[piv_l[-2]]
        if prev_close >= last_l and price < last_l:
            if last_l < prev_l:
                bos_dir = -1
                tags.append("BOS_DN")
            else:
                choch_dir = -1
                tags.append("CHoCH_DN")

    return bos_dir, choch_dir, ("/".join(tags) if tags else "Struct:None")


def _detect_trendline_and_hs(df_closed: pd.DataFrame, lookback: int = 45) -> tuple[int, str]:
    sub = df_closed.tail(lookback).reset_index(drop=True)
    if len(sub) < 20:
        return 0, ""

    highs = sub["high"].astype(float).to_numpy()
    lows = sub["low"].astype(float).to_numpy()
    closes = sub["close"].astype(float).to_numpy()
    price = float(closes[-1])
    prev_close = float(closes[-2])

    piv_h = [i for i in range(2, len(sub) - 2) if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]]
    piv_l = [i for i in range(2, len(sub) - 2) if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]]

    if len(piv_h) >= 3:
        i1, i2, i3 = piv_h[-3], piv_h[-2], piv_h[-1]
        ls, hd, rs = highs[i1], highs[i2], highs[i3]
        neck = float(np.min(lows[i1 : i3 + 1]))
        if hd > ls and hd > rs and abs(ls - rs) <= max(1.8, (hd - min(ls, rs)) * 0.45):
            if prev_close >= neck and price < neck:
                return -1, "Head & Shoulders"

    if len(piv_l) >= 3:
        i1, i2, i3 = piv_l[-3], piv_l[-2], piv_l[-1]
        ls, hd, rs = lows[i1], lows[i2], lows[i3]
        neck = float(np.max(highs[i1 : i3 + 1]))
        if hd < ls and hd < rs and abs(ls - rs) <= max(1.8, (max(ls, rs) - hd) * 0.45):
            if prev_close <= neck and price > neck:
                return 1, "Inverse H&S"

    if len(piv_h) >= 2:
        x1, x2 = piv_h[-2], piv_h[-1]
        if x2 > x1:
            slope = (highs[x2] - highs[x1]) / (x2 - x1)
            line_now = highs[x2] + slope * ((len(sub) - 1) - x2)
            line_prev = highs[x2] + slope * ((len(sub) - 2) - x2)
            if slope <= 0 and prev_close <= line_prev and price > line_now:
                return 1, "Trendline Break UP"

    if len(piv_l) >= 2:
        x1, x2 = piv_l[-2], piv_l[-1]
        if x2 > x1:
            slope = (lows[x2] - lows[x1]) / (x2 - x1)
            line_now = lows[x2] + slope * ((len(sub) - 1) - x2)
            line_prev = lows[x2] + slope * ((len(sub) - 2) - x2)
            if slope >= 0 and prev_close >= line_prev and price < line_now:
                return -1, "Trendline Break DOWN"

    return 0, ""


def _has_sr_retest_confirmation(df_closed: pd.DataFrame, direction: str, lookback: int = 25) -> bool:
    sub = df_closed.tail(lookback).reset_index(drop=True)
    if len(sub) < 12:
        return False

    opens = sub["open"].astype(float)
    highs = sub["high"].astype(float)
    lows = sub["low"].astype(float)
    closes = sub["close"].astype(float)

    o, h, l, c = float(opens.iloc[-1]), float(highs.iloc[-1]), float(lows.iloc[-1]), float(closes.iloc[-1])
    rng = max(0.01, h - l)

    if direction == "SELL":
        upper_wick = h - max(o, c)
        rejection = (c < o) and (upper_wick >= rng * 0.25)
        recent_high = float(highs.iloc[-12:-2].max())
        retest = (h >= recent_high - 1.2) and (c < recent_high)
        return rejection or retest

    if direction == "BUY":
        lower_wick = min(o, c) - l
        rejection = (c > o) and (lower_wick >= rng * 0.25)
        recent_low = float(lows.iloc[-12:-2].min())
        retest = (l <= recent_low + 1.2) and (c > recent_low)
        return rejection or retest

    return False


def _is_near_swing_extreme(df_closed: pd.DataFrame, direction: str, buffer_pts: float = 4.0) -> bool:
    win = df_closed.tail(45)
    if len(win) < 15:
        return False
    price = float(win["close"].astype(float).iloc[-1])
    if direction == "SELL":
        recent_low = float(win["low"].astype(float).min())
        return (price - recent_low) < buffer_pts
    if direction == "BUY":
        recent_high = float(win["high"].astype(float).max())
        return (recent_high - price) < buffer_pts
    return False


def _is_strong_m1_candle(df_closed: pd.DataFrame, candle: pd.Series, direction: str) -> bool:
    open_p = float(candle["open"])
    close_p = float(candle["close"])
    high_p = float(candle["high"])
    low_p = float(candle["low"])

    rng = high_p - low_p
    body = abs(close_p - open_p)
    if rng <= 0 or body <= 0:
        return False

    recent_bodies = (df_closed["close"].astype(float) - df_closed["open"].astype(float)).abs().iloc[-20:-1]
    avg_body = float(recent_bodies.mean()) if len(recent_bodies) > 0 else body
    min_body = max(0.55, avg_body * 0.85)
    body_ratio = body / rng

    if direction == "bullish":
        upper_wick = high_p - close_p
        return bool(close_p > open_p and body >= min_body and body_ratio >= 0.52 and upper_wick <= body * 0.95)
    if direction == "bearish":
        lower_wick = close_p - low_p
        return bool(close_p < open_p and body >= min_body and body_ratio >= 0.52 and lower_wick <= body * 0.95)
    return False


def _detect_m1_pattern_and_level(df_closed: pd.DataFrame, lookback: int = 35) -> tuple[int, str, float | None]:
    sub = df_closed.iloc[-lookback:].reset_index(drop=True)
    if len(sub) < 12:
        return 0, "", None

    highs = sub["high"].astype(float)
    lows = sub["low"].astype(float)
    closes = sub["close"].astype(float)

    entry = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2])

    prior_high = float(highs.iloc[:-1].tail(16).max())
    prior_low = float(lows.iloc[:-1].tail(16).min())

    if prev_close <= prior_high and entry > prior_high and (entry - prior_high) <= 2.6:
        return 1, "M1 Swing Break UP", prior_high

    if prev_close >= prior_low and entry < prior_low and (prior_low - entry) <= 2.6:
        return -1, "M1 Swing Break DOWN", prior_low

    tail_highs = highs.iloc[-10:-1]
    tail_lows = lows.iloc[-10:-1]
    if len(tail_highs) >= 4:
        res_lvl = float(tail_highs.quantile(0.75))
        if prev_close <= res_lvl and entry > res_lvl and (entry - res_lvl) <= 2.4:
            return 1, "M1 Micro Range Break UP", res_lvl

    if len(tail_lows) >= 4:
        sup_lvl = float(tail_lows.quantile(0.25))
        if prev_close >= sup_lvl and entry < sup_lvl and (sup_lvl - entry) <= 2.4:
            return -1, "M1 Micro Range Break DOWN", sup_lvl

    return 0, "", None


def _extract_struct_pattern_direction(struct_eval: dict | None) -> tuple[int, str]:
    if not isinstance(struct_eval, dict):
        return 0, ""

    s_action = struct_eval.get("action", "HOLD")
    reason = str(struct_eval.get("reason", ""))
    if s_action == "BUY":
        match = re.search(r"ClosedPattern UP \(([^)]+)\)", reason)
        return 1, match.group(1) if match else "StructPattern UP"
    if s_action == "SELL":
        match = re.search(r"ClosedPattern DOWN \(([^)]+)\)", reason)
        return -1, match.group(1) if match else "StructPattern DOWN"
    return 0, ""


def _is_near_round_level(price: float, tolerance: float = 0.25) -> bool:
    nearest_5 = round(price / 5.0) * 5.0
    return abs(price - nearest_5) <= tolerance


def _is_extended_move(df_closed: pd.DataFrame, direction: str, bars: int = 8, max_impulse: float = 8.0) -> bool:
    win = df_closed.tail(bars)
    if len(win) < bars:
        return False
    start_open = float(win["open"].astype(float).iloc[0])
    last_close = float(win["close"].astype(float).iloc[-1])
    if direction == "SELL":
        return (start_open - last_close) >= max_impulse
    if direction == "BUY":
        return (last_close - start_open) >= max_impulse
    return False


def _find_structure_tp(
    df_closed: pd.DataFrame,
    direction: str,
    entry: float,
    min_tp_dist: float = 4.5,
    max_tp_dist: float = 6.5,
    buffer_pts: float = 0.45,
) -> tuple[float, str]:
    win = df_closed.tail(60)
    fallback_dist = round((min_tp_dist + max_tp_dist) / 2.0, 2)

    if direction == "SELL":
        candidate_lows = win["low"].astype(float)
        below_lows = candidate_lows[candidate_lows < (entry - min_tp_dist)]
        if len(below_lows) == 0:
            return round(entry - fallback_dist, 2), f"TrendTP-{fallback_dist:.1f}"
        near_lows = below_lows[below_lows >= (entry - max_tp_dist - buffer_pts)]
        target_lvl = float(near_lows.max()) if len(near_lows) > 0 else float(below_lows.max())
        raw_tp = round(target_lvl + buffer_pts, 2)
        dist = entry - raw_tp
        if dist < min_tp_dist or dist > (max_tp_dist + 2.5):
            return round(entry - fallback_dist, 2), f"TrendTP-{fallback_dist:.1f}"
        clamped_dist = min(max_tp_dist, max(min_tp_dist, round(dist, 2)))
        return round(entry - clamped_dist, 2), f"Sup@{target_lvl:.2f}"

    if direction == "BUY":
        candidate_highs = win["high"].astype(float)
        above_highs = candidate_highs[candidate_highs > (entry + min_tp_dist)]
        if len(above_highs) == 0:
            return round(entry + fallback_dist, 2), f"TrendTP+{fallback_dist:.1f}"
        near_highs = above_highs[above_highs <= (entry + max_tp_dist + buffer_pts)]
        target_lvl = float(near_highs.min()) if len(near_highs) > 0 else float(above_highs.min())
        raw_tp = round(target_lvl - buffer_pts, 2)
        dist = raw_tp - entry
        if dist < min_tp_dist or dist > (max_tp_dist + 2.5):
            return round(entry + fallback_dist, 2), f"TrendTP+{fallback_dist:.1f}"
        clamped_dist = min(max_tp_dist, max(min_tp_dist, round(dist, 2)))
        return round(entry + clamped_dist, 2), f"Res@{target_lvl:.2f}"

    return round(entry - fallback_dist, 2), f"TrendTP-{fallback_dist:.1f}"


def _evaluate_combos(
    direction: str,
    m15_bias: int,
    h4_bias: int,
    fib_ok: bool,
    ob_ok: bool,
    strong_candle: bool,
    div_ok: bool,
    choch_ok: bool,
    retest_ok: bool,
    pattern_ok: bool,
    rsi_ok: bool,
) -> tuple[bool, list[str]]:
    want_bias = 1 if direction == "BUY" else -1
    matched: list[str] = []

    if (m15_bias == want_bias and h4_bias == want_bias) and (fib_ok or ob_ok) and strong_candle:
        matched.append("ComboA")

    if div_ok and choch_ok and retest_ok:
        matched.append("ComboB")

    if pattern_ok and rsi_ok and strong_candle:
        matched.append("ComboC")

    return len(matched) > 0, matched


def evaluate_m1_opportunity(
    df_m1: pd.DataFrame,
    df_m15: pd.DataFrame | None = None,
    df_4h: pd.DataFrame | None = None,
    min_confirmations: int = 4,
    min_rr: float = 1.25,
    max_sl_points: float = 4.6,
    min_tp_dist: float = 4.5,
    max_tp_dist: float = 6.5,
    fundamental_bias: int = 0,
    news_mode: str = "NORMAL",
    allow_high_score_without_combo: bool = True,
    high_score_bypass_min: int = 6,
) -> dict:
    if df_m1 is None or len(df_m1) < 65:
        return {"action": "HOLD", "reason": "HOLD [M1: Not enough candles]"}

    closed = df_m1.iloc[:-1].reset_index(drop=True)
    if len(closed) < 60:
        return {"action": "HOLD", "reason": "HOLD [M1: Not enough closed candles]"}

    m15_bias = _get_trend_bias(df_m15)
    h4_bias = _get_trend_bias(df_4h)

    latest = closed.iloc[-1]
    entry = float(latest["close"])
    closes = closed["close"].astype(float)

    ema_fast = float(closes.ewm(span=9, adjust=False).mean().iloc[-1])
    ema_mid = float(closes.ewm(span=21, adjust=False).mean().iloc[-1])

    strong_bull = _is_strong_m1_candle(closed, latest, "bullish")
    strong_bear = _is_strong_m1_candle(closed, latest, "bearish")

    pat_dir, pat_name, _ = _detect_m1_pattern_and_level(closed, lookback=35)
    struct_eval = evaluate_opportunity(df=df_m1, df_4h=df_4h, lookback=45, min_confirmations=3)
    struct_dir, struct_name = _extract_struct_pattern_direction(struct_eval)
    tl_hs_dir, tl_hs_name = _detect_trendline_and_hs(closed, lookback=45)

    pattern_dir = pat_dir or struct_dir or tl_hs_dir
    pattern_label = " + ".join([x for x in [pat_name, struct_name, tl_hs_name] if x]) or "None"

    bos_dir, choch_dir, struct_tag = _detect_bos_choch(closed, lookback=40)
    fib_buy_ok, fib_buy_tag = _compute_fib_ote_zone(closed, "BUY")
    fib_sell_ok, fib_sell_tag = _compute_fib_ote_zone(closed, "SELL")
    ob_buy_ok, ob_buy_tag = _detect_order_block_alignment(closed, "BUY")
    ob_sell_ok, ob_sell_tag = _detect_order_block_alignment(closed, "SELL")

    rsi = _compute_rsi(closes, period=14)
    rsi_buy_ok = 45.0 <= rsi <= 72.0
    rsi_sell_ok = 28.0 <= rsi <= 55.0

    div_dir = _detect_rsi_divergence(closed, period=14, lookback=24)
    retest_buy_ok = _has_sr_retest_confirmation(closed, "BUY")
    retest_sell_ok = _has_sr_retest_confirmation(closed, "SELL")

    ranges = (closed["high"].astype(float) - closed["low"].astype(float)).iloc[-16:-1]
    avg_rng = float(ranges.mean()) if len(ranges) > 0 else 1.0
    last_rng = float(latest["high"]) - float(latest["low"])
    overextended = last_rng > max(3.4, avg_rng * 2.9)

    near_round = _is_near_round_level(entry, tolerance=0.25)
    extended_sell = _is_extended_move(closed, "SELL", bars=8, max_impulse=8.0)
    extended_buy = _is_extended_move(closed, "BUY", bars=8, max_impulse=8.0)
    near_swing_low = _is_near_swing_extreme(closed, "SELL", buffer_pts=4.0)
    near_swing_high = _is_near_swing_extreme(closed, "BUY", buffer_pts=4.0)

    buy_factors = {
        "Pat": pattern_dir == 1,
        "BOS/CHoCH": (bos_dir == 1 or choch_dir == 1),
        "Fib": fib_buy_ok,
        "OB": ob_buy_ok,
        "RSI": rsi_buy_ok,
        "Div": div_dir == 1,
        "Retest": retest_buy_ok,
        "Candle": strong_bull,
        "EMA": (entry > ema_fast and ema_fast >= ema_mid),
        "HTF": (m15_bias >= 0 or h4_bias >= 0),
        "News": fundamental_bias == 1,
    }
    sell_factors = {
        "Pat": pattern_dir == -1,
        "BOS/CHoCH": (bos_dir == -1 or choch_dir == -1),
        "Fib": fib_sell_ok,
        "OB": ob_sell_ok,
        "RSI": rsi_sell_ok,
        "Div": div_dir == -1,
        "Retest": retest_sell_ok,
        "Candle": strong_bear,
        "EMA": (entry < ema_fast and ema_fast <= ema_mid),
        "HTF": (m15_bias <= 0 or h4_bias <= 0),
        "News": fundamental_bias == -1,
    }

    bull_score = sum(1 for v in buy_factors.values() if v)
    bear_score = sum(1 for v in sell_factors.values() if v)
    total_factors = len(buy_factors)
    req_conf = max(4, min_confirmations)

    buy_combo_ok, buy_combos = _evaluate_combos(
        direction="BUY",
        m15_bias=m15_bias,
        h4_bias=h4_bias,
        fib_ok=fib_buy_ok,
        ob_ok=ob_buy_ok,
        strong_candle=strong_bull,
        div_ok=(div_dir == 1),
        choch_ok=(choch_dir == 1),
        retest_ok=retest_buy_ok,
        pattern_ok=(pattern_dir == 1),
        rsi_ok=rsi_buy_ok,
    )
    sell_combo_ok, sell_combos = _evaluate_combos(
        direction="SELL",
        m15_bias=m15_bias,
        h4_bias=h4_bias,
        fib_ok=fib_sell_ok,
        ob_ok=ob_sell_ok,
        strong_candle=strong_bear,
        div_ok=(div_dir == -1),
        choch_ok=(choch_dir == -1),
        retest_ok=retest_sell_ok,
        pattern_ok=(pattern_dir == -1),
        rsi_ok=rsi_sell_ok,
    )

    high_score_bypass_buy = allow_high_score_without_combo and bull_score >= high_score_bypass_min
    high_score_bypass_sell = allow_high_score_without_combo and bear_score >= high_score_bypass_min

    buy_ok = (
        bull_score >= req_conf
        and (buy_combo_ok or high_score_bypass_buy)
        and not overextended
        and not near_round
        and not near_swing_high
        and not extended_buy
        and not (bos_dir == -1 and choch_dir == -1)
    )
    sell_ok = (
        bear_score >= req_conf
        and (sell_combo_ok or high_score_bypass_sell)
        and not overextended
        and not near_round
        and not near_swing_low
        and not extended_sell
        and not (bos_dir == 1 and choch_dir == 1)
    )

    if buy_ok and (not sell_ok or bull_score >= bear_score):
        active = [k for k, v in buy_factors.items() if v]
        combo_label = ",".join(buy_combos) if buy_combos else f"HighScore>={high_score_bypass_min}"
        tp, tp_tag = _find_structure_tp(closed, "BUY", entry, min_tp_dist, max_tp_dist, 0.45)
        risk = max(2.6, min(max_sl_points, round((tp - entry) / min_rr, 2)))
        return {
            "action": "BUY",
            "entry": round(entry, 2),
            "sl": round(entry - risk, 2),
            "tp": tp,
            "confidence": bull_score,
            "reason": (
                f"BUY ({bull_score}/{total_factors} [{','.join(active)}], Combos:{combo_label}, "
                f"RSI:{rsi:.1f}, Div:{div_dir}, {struct_tag}, {fib_buy_tag}, {ob_buy_tag}): {pattern_label}, TP->{tp_tag}"
            ),
        }

    if sell_ok:
        active = [k for k, v in sell_factors.items() if v]
        combo_label = ",".join(sell_combos) if sell_combos else f"HighScore>={high_score_bypass_min}"
        tp, tp_tag = _find_structure_tp(closed, "SELL", entry, min_tp_dist, max_tp_dist, 0.45)
        risk = max(2.6, min(max_sl_points, round((entry - tp) / min_rr, 2)))
        return {
            "action": "SELL",
            "entry": round(entry, 2),
            "sl": round(entry + risk, 2),
            "tp": tp,
            "confidence": bear_score,
            "reason": (
                f"SELL ({bear_score}/{total_factors} [{','.join(active)}], Combos:{combo_label}, "
                f"RSI:{rsi:.1f}, Div:{div_dir}, {struct_tag}, {fib_sell_tag}, {ob_sell_tag}): {pattern_label}, TP->{tp_tag}"
            ),
        }

    return {
        "action": "HOLD",
        "reason": (
            f"HOLD [M15:{m15_bias}, 4H:{h4_bias}, News:{news_mode}({fundamental_bias}), RSI:{rsi:.1f}, Div:{div_dir}, {struct_tag}, "
            f"ComboB:{buy_combo_ok}, ComboS:{sell_combo_ok}, RetB:{retest_buy_ok}, RetS:{retest_sell_ok}, FibB:{fib_buy_ok}, FibS:{fib_sell_ok}, "
            f"OBB:{ob_buy_ok}, OBS:{ob_sell_ok}, LowGuard:{near_swing_low}, HighGuard:{near_swing_high}, ExtS:{extended_sell}, ExtB:{extended_buy}] "
            f"(Pat:{pattern_label}, B:{bull_score}/{total_factors}, S:{bear_score}/{total_factors})"
        ),
    }


def _call_execute_trade(
    symbol: str,
    action: str,
    sl_price: float,
    tp_price: float,
    risk_percent: float,
    max_daily_loss_percent: float,
    chosen_lot: float,
    daily_profit_target_usd: float = 25.0,
    magic_number: int = MAGIC_NUMBER,
) -> dict:
    sig = inspect.signature(execute_trade)
    kwargs = {
        "symbol": symbol,
        "action": action,
        "sl_price": sl_price,
        "tp_price": tp_price,
        "risk_percent": risk_percent,
        "max_daily_loss_percent": max_daily_loss_percent,
    }
    if "fixed_lot" in sig.parameters:
        kwargs["fixed_lot"] = chosen_lot
    if "daily_profit_target_usd" in sig.parameters:
        kwargs["daily_profit_target_usd"] = daily_profit_target_usd
    if "magic_number" in sig.parameters:
        kwargs["magic_number"] = magic_number
    return execute_trade(**kwargs)


def _count_today_trades(symbol: str, magic_number: int = MAGIC_NUMBER) -> int:
    start_of_day = datetime.datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    deals = mt5.history_deals_get(start_of_day, datetime.datetime.now() + datetime.timedelta(minutes=1))
    if not deals:
        return 0
    count = 0
    for d in deals:
        if getattr(d, "symbol", "") == symbol and getattr(d, "magic", 0) == magic_number:
            if getattr(d, "entry", None) == mt5.DEAL_ENTRY_IN:
                count += 1
    return count


def _count_recent_losses(symbol: str, magic_number: int = MAGIC_NUMBER, lookback_deals: int = 6) -> int:
    start_of_day = datetime.datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    deals = mt5.history_deals_get(start_of_day, datetime.datetime.now() + datetime.timedelta(minutes=1))
    if not deals:
        return 0
    closed_profits = [
        float(getattr(d, "profit", 0.0))
        for d in deals
        if getattr(d, "symbol", "") == symbol
        and getattr(d, "magic", 0) == magic_number
        and getattr(d, "entry", None) == mt5.DEAL_ENTRY_OUT
    ]
    streak = 0
    for p in reversed(closed_profits[-lookback_deals:]):
        if p < 0:
            streak += 1
        else:
            break
    return streak


def _train_regime_ai(regime_ai: MarketRegimeAI, symbol: str, now_str: str) -> float:
    df_train = fetch_rates_df(symbol=symbol, timeframe=mt5.TIMEFRAME_M15, bars=300)
    if df_train is None or len(df_train) < 80:
        print(f"[{now_str}] RegimeAI: Insufficient M15 history for training (using fallback)")
        return time.time()
    info = regime_ai.fit(df_train, min_rows=80)
    print(f"[{now_str}] RegimeAI train: {info}")
    return time.time()


def run_auto_bot(
    symbol: str = "GOLD",
    timeframe=mt5.TIMEFRAME_M1,
    min_confirmations: int = 4,
    risk_percent: float = 0.5,
    max_daily_loss_percent: float = 2.5,
    normal_lot: float = 0.01,
    high_sure_lot: float = 0.02,
    high_sure_min_score: int = 6,
    allow_high_score_without_combo: bool = True,
    daily_profit_target_usd: float = 25.0,
    stop_after_consecutive_wins: int = 0,
    max_daily_trades: int = 12,
    max_loss_streak: int = 2,
    poll_seconds: int = 5,
    be_trigger_ratio: float = 0.55,
    tp_lock_ratio: float = 0.65,
    profit_lock_ratio: float = 0.45,
    max_slippage_points: float = 5.0,
    max_spread_price: float = 0.65,
    min_tp_dist: float = 4.5,
    max_tp_dist: float = 6.5,
    min_rr: float = 1.25,
    enable_regime_ai: bool = True,
    regime_min_confidence: float = 0.60,
    retrain_interval_sec: int = 3600,
):
    if not mt5.initialize():
        print(f"MT5 initialize failed: {mt5.last_error()}")
        return

    if not mt5.symbol_select(symbol, True):
        print(f"Failed to select symbol {symbol}")
        mt5.shutdown()
        return

    news_engine = FundamentalNewsEngine(
        currencies=("USD",),
        pre_news_freeze_min=5,
        post_news_freeze_min=2,
        reaction_window_min=25,
        cache_seconds=120,
    )

    regime_ai = MarketRegimeAI()
    last_regime_train_ts = 0.0
    if enable_regime_ai:
        start_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        last_regime_train_ts = _train_regime_ai(regime_ai, symbol=symbol, now_str=start_str)

    print(
        f"M1 Auto Bot started on {symbol} (ComboA/B/C + 11-Factor + News + RegimeAI={enable_regime_ai}) | "
        f"MinConf: {min_confirmations}/11 | Lots: {normal_lot:.2f}/{high_sure_lot:.2f} (6+) | Target: ${daily_profit_target_usd:.2f}"
    )
    last_candle_time = None
    last_entry_ts = 0.0
    min_entry_gap_sec = 420

    try:
        while True:
            sync_closed_trades(symbol=symbol, open_notepad=False)

            mgmt_msgs = manage_open_positions(
                symbol=symbol,
                magic_number=MAGIC_NUMBER,
                be_trigger_ratio=be_trigger_ratio,
                tp_lock_ratio=tp_lock_ratio,
                profit_lock_ratio=profit_lock_ratio,
            )
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for m in mgmt_msgs:
                print(f"[{now_str}] Position Mgmt: {m}")

            if enable_regime_ai and (time.time() - last_regime_train_ts) >= retrain_interval_sec:
                last_regime_train_ts = _train_regime_ai(regime_ai, symbol=symbol, now_str=now_str)

            df_m1 = fetch_rates_df(symbol=symbol, timeframe=timeframe, bars=160)
            if df_m1 is None:
                time.sleep(poll_seconds)
                continue

            candle_time = df_m1["time"].iloc[-1]
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if candle_time != last_candle_time:
                last_candle_time = candle_time
                df_m15 = fetch_rates_df(symbol=symbol, timeframe=mt5.TIMEFRAME_M15, bars=120)
                df_4h = fetch_rates_df(symbol=symbol, timeframe=mt5.TIMEFRAME_H4, bars=80)

                today_pnl = get_today_realized_pnl(symbol=symbol, magic_number=MAGIC_NUMBER)
                if daily_profit_target_usd > 0 and today_pnl >= daily_profit_target_usd:
                    print(f"[{now_str}] {symbol}: HOLD [Daily profit target reached: ${today_pnl:.2f} >= ${daily_profit_target_usd:.2f}]")
                    time.sleep(poll_seconds)
                    continue

                loss_streak = _count_recent_losses(symbol=symbol, magic_number=MAGIC_NUMBER)
                if loss_streak >= max_loss_streak:
                    print(f"[{now_str}] {symbol}: HOLD [Loss streak guard active: {loss_streak} consecutive SL hits]")
                    time.sleep(poll_seconds)
                    continue

                tick = mt5.symbol_info_tick(symbol)
                live_spread = round(float(tick.ask) - float(tick.bid), 3) if tick is not None else 0.0
                spread_ok = live_spread <= max_spread_price

                closed_m1 = df_m1.iloc[:-1]
                ranges = (closed_m1["high"].astype(float) - closed_m1["low"].astype(float)).iloc[-16:-1]
                avg_rng = float(ranges.mean()) if len(ranges) > 0 else 1.0
                last_rng = float(closed_m1["high"].astype(float).iloc[-1]) - float(closed_m1["low"].astype(float).iloc[-1])
                m1_spike = last_rng > max(3.4, avg_rng * 2.9)

                news_state = news_engine.evaluate_news_state(
                    live_spread=live_spread,
                    max_normal_spread=max_spread_price,
                    m1_spike_detected=m1_spike,
                )

                if news_state.get("freeze_entries"):
                    print(f"[{now_str}] {symbol}: HOLD [{news_state.get('summary', 'NewsFreeze')}]")
                    time.sleep(poll_seconds)
                    continue

                setup = evaluate_m1_opportunity(
                    df_m1=df_m1,
                    df_m15=df_m15,
                    df_4h=df_4h,
                    min_confirmations=min_confirmations,
                    min_rr=min_rr,
                    min_tp_dist=min_tp_dist,
                    max_tp_dist=max_tp_dist,
                    fundamental_bias=int(news_state.get("fundamental_bias", 0)),
                    news_mode=str(news_state.get("news_mode", "NORMAL")),
                    allow_high_score_without_combo=allow_high_score_without_combo,
                    high_score_bypass_min=high_sure_min_score,
                )
                action = setup.get("action", "HOLD")

                if action in ("BUY", "SELL"):
                    reason_str = setup.get("reason", f"{action} signal")

                    regime_tag = "RegimeAI:OFF"
                    if enable_regime_ai:
                        regime_state = regime_ai.predict_regime(df_m15, spread_ok=spread_ok)
                        regime_name = regime_state.get("regime", "RANGE")
                        regime_conf = float(regime_state.get("confidence", 0.0))
                        regime_src = regime_state.get("source", "fallback")
                        regime_tag = f"RegimeAI:{regime_name} {regime_conf:.0%} {regime_src}"

                        if not regime_state.get("allow_trade", False) or regime_conf < regime_min_confidence:
                            print(
                                f"[{now_str}] {symbol}: HOLD [RegimeAI Gate: {regime_state.get('reason', 'Blocked')}] ({reason_str})"
                            )
                            time.sleep(poll_seconds)
                            continue

                    if _has_open_position(symbol=symbol, magic_number=MAGIC_NUMBER):
                        print(f"[{now_str}] {symbol}: HOLD [Open position already active] ({reason_str})")
                        time.sleep(poll_seconds)
                        continue

                    elapsed_gap = time.time() - last_entry_ts
                    if last_entry_ts > 0 and elapsed_gap < min_entry_gap_sec:
                        print(f"[{now_str}] {symbol}: HOLD [Entry spacing guard: {int(elapsed_gap)}s/{min_entry_gap_sec}s] ({reason_str})")
                        time.sleep(poll_seconds)
                        continue

                    today_count = _count_today_trades(symbol=symbol, magic_number=MAGIC_NUMBER)
                    if today_count >= max_daily_trades:
                        print(f"[{now_str}] {symbol}: HOLD [Daily trade cap reached: {today_count}/{max_daily_trades}]")
                        time.sleep(poll_seconds)
                        continue

                    chosen_lot, lot_note = _choose_lot_by_confidence(
                        reason=reason_str,
                        normal_lot=normal_lot,
                        high_sure_lot=high_sure_lot,
                        high_sure_min_score=high_sure_min_score,
                    )
                    sig_entry = float(setup.get("entry") or 0.0)
                    sig_sl = float(setup["sl"])
                    sig_tp = float(setup["tp"])

                    ok_live, skip_reason, live_entry, live_sl, live_tp = _prepare_live_sl_tp(
                        symbol=symbol,
                        action=action,
                        signal_entry=sig_entry,
                        signal_sl=sig_sl,
                        signal_tp=sig_tp,
                        max_slippage_points=max_slippage_points,
                        max_spread_price=max_spread_price,
                        min_tp_dist=min_tp_dist,
                        max_tp_dist=max_tp_dist,
                        min_rr=min_rr,
                    )

                    print(
                        f"[{now_str}] Signal: {reason_str} | {regime_tag} | {lot_note} | "
                        f"SigEntry: {sig_entry:.2f} -> Live: {live_entry:.2f} | SL: {live_sl:.2f} | TP: {live_tp:.2f}"
                    )

                    if not ok_live:
                        print(f"[{now_str}] Execution skipped: {skip_reason}")
                        time.sleep(poll_seconds)
                        continue

                    trade_res = _call_execute_trade(
                        symbol=symbol,
                        action=action,
                        sl_price=live_sl,
                        tp_price=live_tp,
                        risk_percent=risk_percent,
                        max_daily_loss_percent=max_daily_loss_percent,
                        chosen_lot=chosen_lot,
                        daily_profit_target_usd=daily_profit_target_usd,
                        magic_number=MAGIC_NUMBER,
                    )
                    if trade_res.get("ok"):
                        last_entry_ts = time.time()
                        msg = trade_res["message"]
                        print(f"[{now_str}] Execution: {msg}")
                        ticket = _extract_ticket_from_message(msg)
                        lot_used = _extract_lot_from_message(msg, default_lot=chosen_lot)
                        log_trade_opened(
                            ticket=ticket,
                            symbol=symbol,
                            action=action,
                            lot=lot_used,
                            entry_price=live_entry,
                            sl_price=live_sl,
                            tp_price=live_tp,
                            reason=f"{reason_str} [{regime_tag}] [{lot_note}]",
                            open_notepad=False,
                        )
                    else:
                        print(f"[{now_str}] Execution: Order failed. {trade_res['message']}")
                else:
                    hold_reason = setup.get("reason", "No setup (HOLD)")
                    print(f"[{now_str}] {symbol}: {hold_reason}")

            time.sleep(poll_seconds)

    except KeyboardInterrupt:
        sync_closed_trades(symbol=symbol, open_notepad=False)
        print("M1 Auto Bot stopped by user.")
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    run_auto_bot(
        symbol="GOLD",
        timeframe=mt5.TIMEFRAME_M1,
        min_confirmations=4,
        risk_percent=0.5,
        max_daily_loss_percent=2.5,
        normal_lot=0.01,
        high_sure_lot=0.02,
        high_sure_min_score=6,
        allow_high_score_without_combo=True,
        daily_profit_target_usd=25.0,
        stop_after_consecutive_wins=0,
        max_daily_trades=12,
        max_loss_streak=2,
        poll_seconds=5,
        be_trigger_ratio=0.55,
        tp_lock_ratio=0.65,
        profit_lock_ratio=0.45,
        max_slippage_points=5.0,
        max_spread_price=0.65,
        min_tp_dist=4.5,
        max_tp_dist=6.5,
        min_rr=1.25,
        enable_regime_ai=True,
        regime_min_confidence=0.60,
        retrain_interval_sec=3600,
    )