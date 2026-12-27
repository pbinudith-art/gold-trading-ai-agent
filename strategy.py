import numpy as np
import pandas as pd

from indicators_patterns import (
    detect_channel_breakout,
    detect_double_top_bottom,
    detect_pinbar_rejection,
    fib_retracement_levels,
    find_order_block,
    get_swing_range,
)


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _ensure_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"].astype(float)
    open_p = out["open"].astype(float)

    if "ema_fast" not in out.columns:
        out["ema_fast"] = close.ewm(span=9, adjust=False).mean()

    if "ema_slow" not in out.columns:
        out["ema_slow"] = close.ewm(span=21, adjust=False).mean()

    if "rsi" not in out.columns:
        out["rsi"] = _compute_rsi(close, period=14).fillna(50.0)

    if "pattern" not in out.columns:
        prev_open = open_p.shift(1)
        prev_close = close.shift(1)

        bull_engulf = (
            (close > open_p)
            & (prev_close < prev_open)
            & (close >= prev_open)
            & (open_p <= prev_close)
        )
        bear_engulf = (
            (close < open_p)
            & (prev_close > prev_open)
            & (close <= prev_open)
            & (open_p >= prev_close)
        )

        pattern = pd.Series(0, index=out.index, dtype=int)
        pattern[bull_engulf] = 1
        pattern[bear_engulf] = -1
        out["pattern"] = pattern
    else:
        out["pattern"] = out["pattern"].fillna(0).astype(int)

    return out


def _find_swing_points(series: pd.Series, order: int = 2) -> list[tuple[int, float]]:
    vals = series.astype(float).tolist()
    n = len(vals)
    points: list[tuple[int, float]] = []
    if n < (order * 2 + 3):
        return points

    for i in range(order, n - order):
        left = vals[i - order : i]
        right = vals[i + 1 : i + 1 + order]
        if all(vals[i] >= x for x in left) and all(vals[i] >= x for x in right):
            points.append((i, float(vals[i])))
    return points


def _find_swing_lows(series: pd.Series, order: int = 2) -> list[tuple[int, float]]:
    vals = series.astype(float).tolist()
    n = len(vals)
    points: list[tuple[int, float]] = []
    if n < (order * 2 + 3):
        return points

    for i in range(order, n - order):
        left = vals[i - order : i]
        right = vals[i + 1 : i + 1 + order]
        if all(vals[i] <= x for x in left) and all(vals[i] <= x for x in right):
            points.append((i, float(vals[i])))
    return points


def _line_value_at(x1: int, y1: float, x2: int, y2: float, target_x: int) -> float | None:
    if x2 == x1:
        return None
    slope = (y2 - y1) / float(x2 - x1)
    return float(y2 + slope * float(target_x - x2))


def _count_line_touches(
    sub: pd.DataFrame,
    x1: int,
    y1: float,
    x2: int,
    y2: float,
    side: str,
    end_idx: int,
    touch_tol_ratio: float = 0.00045,
) -> int:
    if x2 <= x1 or end_idx <= x1:
        return 0

    touches = 0
    last_touch_idx = -10
    highs = sub["high"].astype(float).tolist()
    lows = sub["low"].astype(float).tolist()
    closes = sub["close"].astype(float).tolist()

    for k in range(max(0, x1 - 1), min(len(sub), end_idx + 1)):
        line_val = _line_value_at(x1, y1, x2, y2, k)
        if line_val is None or line_val <= 0:
            continue
        tol = max(0.65, line_val * touch_tol_ratio)

        if side == "high":
            if abs(highs[k] - line_val) <= tol and closes[k] <= (line_val + tol * 0.6):
                if k - last_touch_idx >= 2:
                    touches += 1
                    last_touch_idx = k
        elif side == "low":
            if abs(lows[k] - line_val) <= tol and closes[k] >= (line_val - tol * 0.6):
                if k - last_touch_idx >= 2:
                    touches += 1
                    last_touch_idx = k

    return touches


def _find_best_trendline(
    sub: pd.DataFrame,
    points: list[tuple[int, float]],
    side: str,
    end_idx: int,
    min_touches: int = 3,
) -> tuple[int, float, int, float, int] | None:
    if len(points) < 2:
        return None

    best_line: tuple[int, float, int, float, int] | None = None
    best_touches = 0
    recent_pts = points[-5:]

    for i in range(len(recent_pts) - 1):
        for j in range(i + 1, len(recent_pts)):
            x1, y1 = recent_pts[i]
            x2, y2 = recent_pts[j]
            if x2 - x1 < 3 or x2 >= end_idx:
                continue
            touches = _count_line_touches(sub, x1, y1, x2, y2, side=side, end_idx=end_idx)
            if touches >= min_touches and touches >= best_touches:
                best_touches = touches
                best_line = (x1, y1, x2, y2, touches)

    return best_line


def _get_h4_bias(df_4h: pd.DataFrame | None) -> int:
    if df_4h is None or len(df_4h) < 26:
        return 0

    h4 = _ensure_indicators(df_4h.iloc[:-1] if len(df_4h) > 26 else df_4h)
    closes = h4["close"].astype(float)
    ema20 = closes.ewm(span=20, adjust=False).mean()
    ema50 = closes.ewm(span=50, adjust=False).mean()

    last_close = float(closes.iloc[-1])
    last_ema20 = float(ema20.iloc[-1])
    last_ema50 = float(ema50.iloc[-1])

    swing_highs = _find_swing_points(h4["high"], order=2)
    swing_lows = _find_swing_lows(h4["low"], order=2)

    hh_hl_bull = (
        len(swing_highs) >= 2
        and len(swing_lows) >= 2
        and swing_highs[-1][1] > swing_highs[-2][1]
        and swing_lows[-1][1] > swing_lows[-2][1]
    )
    lh_ll_bear = (
        len(swing_highs) >= 2
        and len(swing_lows) >= 2
        and swing_highs[-1][1] < swing_highs[-2][1]
        and swing_lows[-1][1] < swing_lows[-2][1]
    )

    if (last_close >= last_ema20 and last_ema20 >= last_ema50) or (hh_hl_bull and last_close >= last_ema50):
        return 1
    if (last_close <= last_ema20 and last_ema20 <= last_ema50) or (lh_ll_bear and last_close <= last_ema50):
        return -1
    return 0


def _detect_rsi_divergence(df: pd.DataFrame, lookback: int = 25) -> int:
    if "rsi" not in df.columns or len(df) < max(lookback, 15):
        return 0

    sub = df.iloc[-lookback:].reset_index(drop=True)
    lows = sub["low"].astype(float)
    highs = sub["high"].astype(float)
    rsi = sub["rsi"].astype(float)

    swing_low_idxs = [idx for idx, _ in _find_swing_lows(lows, order=2)]
    if len(swing_low_idxs) >= 2:
        i1, i2 = swing_low_idxs[-2], swing_low_idxs[-1]
        if i2 > i1 and lows.iloc[i2] < lows.iloc[i1] and rsi.iloc[i2] > rsi.iloc[i1]:
            return 1

    swing_high_idxs = [idx for idx, _ in _find_swing_points(highs, order=2)]
    if len(swing_high_idxs) >= 2:
        j1, j2 = swing_high_idxs[-2], swing_high_idxs[-1]
        if j2 > j1 and highs.iloc[j2] > highs.iloc[j1] and rsi.iloc[j2] < rsi.iloc[j1]:
            return -1

    return 0


def _detect_head_and_shoulders(df: pd.DataFrame, window: int = 45) -> tuple[int, str | None, float | None]:
    sub = df.iloc[-window:].reset_index(drop=True)
    if len(sub) < 15:
        return 0, None, None

    last_close = float(sub["close"].astype(float).iloc[-1])
    swing_highs = _find_swing_points(sub["high"], order=2)
    swing_lows = _find_swing_lows(sub["low"], order=2)

    if len(swing_highs) >= 3 and len(swing_lows) >= 2:
        (i1, ls), (i2, head), (i3, rs) = swing_highs[-3], swing_highs[-2], swing_highs[-1]
        if i1 < i2 < i3 and head > ls and head > rs:
            shoulder_diff = abs(ls - rs) / max(head, 1e-9)
            if shoulder_diff <= 0.015:
                lows_between = [val for idx, val in swing_lows if i1 <= idx <= i3]
                if len(lows_between) >= 2:
                    neckline = float(min(lows_between[-2:]))
                    if last_close <= neckline * 1.003:
                        return -1, "Head & Shoulders", neckline

    if len(swing_lows) >= 3 and len(swing_highs) >= 2:
        (i1, ls), (i2, head), (i3, rs) = swing_lows[-3], swing_lows[-2], swing_lows[-1]
        if i1 < i2 < i3 and head < ls and head < rs:
            shoulder_diff = abs(ls - rs) / max(abs(head), 1e-9)
            if shoulder_diff <= 0.015:
                highs_between = [val for idx, val in swing_highs if i1 <= idx <= i3]
                if len(highs_between) >= 2:
                    neckline = float(max(highs_between[-2:]))
                    if last_close >= neckline * 0.997:
                        return 1, "Inverse Head & Shoulders", neckline

    return 0, None, None


def _detect_triple_top_bottom(df: pd.DataFrame, window: int = 45) -> tuple[int, str | None, float | None]:
    sub = df.iloc[-window:].reset_index(drop=True)
    if len(sub) < 15:
        return 0, None, None

    last_close = float(sub["close"].astype(float).iloc[-1])
    swing_highs = _find_swing_points(sub["high"], order=2)
    if len(swing_highs) >= 3:
        (i1, h1), (i2, h2), (i3, h3) = swing_highs[-3], swing_highs[-2], swing_highs[-1]
        avg_h = (h1 + h2 + h3) / 3.0
        if avg_h > 0 and (max(h1, h2, h3) - min(h1, h2, h3)) / avg_h <= 0.007:
            trough = float(min(float(sub["low"].iloc[i1 : i3 + 1].min()), float(sub["low"].iloc[-1])))
            if last_close <= trough * 1.005:
                return -1, "Triple Top", trough

    swing_lows = _find_swing_lows(sub["low"], order=2)
    if len(swing_lows) >= 3:
        (i1, l1), (i2, l2), (i3, l3) = swing_lows[-3], swing_lows[-2], swing_lows[-1]
        avg_l = (l1 + l2 + l3) / 3.0
        if avg_l > 0 and (max(l1, l2, l3) - min(l1, l2, l3)) / avg_l <= 0.007:
            peak = float(max(float(sub["high"].iloc[i1 : i3 + 1].max()), float(sub["high"].iloc[-1])))
            if last_close >= peak * 0.995:
                return 1, "Triple Bottom", peak

    return 0, None, None


def _detect_trendline_break_level(df: pd.DataFrame, window: int = 45) -> tuple[int, float | None]:
    sub = df.iloc[-window:].reset_index(drop=True)
    n = len(sub)
    if n < 15:
        return 0, None

    last_idx = n - 1
    closes = sub["close"].astype(float).tolist()

    highs = _find_swing_points(sub["high"], order=2)
    best_high_line = _find_best_trendline(sub, highs, side="high", end_idx=last_idx - 1, min_touches=3)
    if best_high_line is not None:
        x1, y1, x2, y2, _ = best_high_line
        if y2 <= y1:
            line_now = _line_value_at(x1, y1, x2, y2, last_idx)
            broke_recently = any(
                closes[k - 1] <= (_line_value_at(x1, y1, x2, y2, k - 1) or y2)
                and closes[k] > (_line_value_at(x1, y1, x2, y2, k) or y2)
                for k in range(max(x2 + 1, n - 3), n)
            )
            if broke_recently and line_now is not None:
                return 1, line_now

    lows = _find_swing_lows(sub["low"], order=2)
    best_low_line = _find_best_trendline(sub, lows, side="low", end_idx=last_idx - 1, min_touches=3)
    if best_low_line is not None:
        x1, y1, x2, y2, _ = best_low_line
        if y2 >= y1:
            line_now = _line_value_at(x1, y1, x2, y2, last_idx)
            broke_recently = any(
                closes[k - 1] >= (_line_value_at(x1, y1, x2, y2, k - 1) or y2)
                and closes[k] < (_line_value_at(x1, y1, x2, y2, k) or y2)
                for k in range(max(x2 + 1, n - 3), n)
            )
            if broke_recently and line_now is not None:
                return -1, line_now

    return 0, None


def _detect_channels(df: pd.DataFrame, window: int = 45) -> tuple[int, str | None, float | None]:
    sub = df.iloc[-window:].reset_index(drop=True)
    n = len(sub)
    if n < 16:
        return 0, None, None

    last_idx = n - 1
    last_close = float(sub["close"].astype(float).iloc[-1])
    highs = _find_swing_points(sub["high"], order=2)
    lows = _find_swing_lows(sub["low"], order=2)

    best_h = _find_best_trendline(sub, highs, side="high", end_idx=last_idx - 1, min_touches=3)
    best_l = _find_best_trendline(sub, lows, side="low", end_idx=last_idx - 1, min_touches=3)

    if best_h is not None and best_l is not None:
        hx1, hy1, hx2, hy2, h_touches = best_h
        lx1, ly1, lx2, ly2, l_touches = best_l
        if hx2 > hx1 and lx2 > lx1 and max(hx2, lx2) < last_idx and (h_touches + l_touches) >= 6:
            h_slope = (hy2 - hy1) / float(hx2 - hx1)
            l_slope = (ly2 - ly1) / float(lx2 - lx1)
            upper_now = _line_value_at(hx1, hy1, hx2, hy2, last_idx)
            lower_now = _line_value_at(lx1, ly1, lx2, ly2, last_idx)

            if upper_now is not None and lower_now is not None and upper_now > lower_now:
                if abs(h_slope) <= 0.08 and abs(l_slope) <= 0.08:
                    if last_close > upper_now:
                        return 1, f"Horizontal Channel ({h_touches}T) Break UP", upper_now
                    if last_close < lower_now:
                        return -1, f"Horizontal Channel ({l_touches}T) Break DOWN", lower_now

                if h_slope > 0.03 and l_slope > 0.03 and abs(h_slope - l_slope) <= 0.25:
                    if last_close > upper_now:
                        return 1, f"Ascending Channel ({h_touches}T) Break UP", upper_now
                    if last_close < lower_now:
                        return -1, f"Ascending Channel ({l_touches}T) Break DOWN", lower_now

                if h_slope < -0.03 and l_slope < -0.03 and abs(h_slope - l_slope) <= 0.25:
                    if last_close > upper_now:
                        return 1, f"Descending Channel ({h_touches}T) Break UP", upper_now
                    if last_close < lower_now:
                        return -1, f"Descending Channel ({l_touches}T) Break DOWN", lower_now

    return 0, None, None


def _detect_flags(df: pd.DataFrame, window: int = 45) -> tuple[int, str | None, float | None]:
    sub = df.iloc[-window:].reset_index(drop=True)
    n = len(sub)
    if n < 18:
        return 0, None, None

    split = max(7, n // 2)
    pole = sub.iloc[:split]
    flag = sub.iloc[split:].reset_index(drop=True)
    if len(flag) < 10:
        return 0, None, None

    pole_open = float(pole["open"].astype(float).iloc[0])
    pole_close = float(pole["close"].astype(float).iloc[-1])
    last_close = float(flag["close"].astype(float).iloc[-1])
    last_idx = len(flag) - 1

    f_highs = _find_swing_points(flag["high"], order=1)
    f_lows = _find_swing_lows(flag["low"], order=1)

    best_fh = _find_best_trendline(flag, f_highs, side="high", end_idx=last_idx - 1, min_touches=3)
    best_fl = _find_best_trendline(flag, f_lows, side="low", end_idx=last_idx - 1, min_touches=3)

    if best_fh is not None and best_fl is not None:
        hx1, hy1, hx2, hy2, h_touches = best_fh
        lx1, ly1, lx2, ly2, l_touches = best_fl
        if hx2 > hx1 and lx2 > lx1 and max(hx2, lx2) < last_idx:
            h_slope = (hy2 - hy1) / float(hx2 - hx1)
            l_slope = (ly2 - ly1) / float(lx2 - lx1)
            upper_now = _line_value_at(hx1, hy1, hx2, hy2, last_idx)
            lower_now = _line_value_at(lx1, ly1, lx2, ly2, last_idx)

            if (
                pole_close > pole_open
                and h_slope < -0.02
                and l_slope < -0.02
                and abs(h_slope - l_slope) <= 0.30
                and h_touches >= 3
                and upper_now is not None
                and last_close > upper_now
            ):
                return 1, f"Bullish Flag ({h_touches}T)", upper_now

            if (
                pole_close < pole_open
                and h_slope > 0.02
                and l_slope > 0.02
                and abs(h_slope - l_slope) <= 0.30
                and l_touches >= 3
                and lower_now is not None
                and last_close < lower_now
            ):
                return -1, f"Bearish Flag ({l_touches}T)", lower_now

    return 0, None, None


def _detect_triangles(df: pd.DataFrame, window: int = 45) -> tuple[int, str | None, float | None]:
    sub = df.iloc[-window:].reset_index(drop=True)
    n = len(sub)
    if n < 16:
        return 0, None, None

    last_idx = n - 1
    last_close = float(sub["close"].astype(float).iloc[-1])
    highs = _find_swing_points(sub["high"], order=2)
    lows = _find_swing_lows(sub["low"], order=2)

    best_h = _find_best_trendline(sub, highs, side="high", end_idx=last_idx - 1, min_touches=3)
    best_l = _find_best_trendline(sub, lows, side="low", end_idx=last_idx - 1, min_touches=3)

    if best_h is not None and best_l is not None:
        hx1, hy1, hx2, hy2, h_touches = best_h
        lx1, ly1, lx2, ly2, l_touches = best_l
        if hx2 > hx1 and lx2 > lx1 and max(hx2, lx2) < last_idx:
            h_slope = (hy2 - hy1) / float(hx2 - hx1)
            l_slope = (ly2 - ly1) / float(lx2 - lx1)
            upper_now = _line_value_at(hx1, hy1, hx2, hy2, last_idx)
            lower_now = _line_value_at(lx1, ly1, lx2, ly2, last_idx)

            if upper_now is not None and lower_now is not None and upper_now > lower_now:
                if abs(h_slope) <= 0.06 and l_slope > 0.04 and h_touches >= 3 and last_close > upper_now:
                    return 1, f"Ascending Triangle ({h_touches}T)", upper_now

                if h_slope < -0.04 and abs(l_slope) <= 0.06 and l_touches >= 3 and last_close < lower_now:
                    return -1, f"Descending Triangle ({l_touches}T)", lower_now

                if h_slope < -0.02 and l_slope > 0.02:
                    if h_touches >= 3 and last_close > upper_now:
                        return 1, f"Symmetrical Triangle ({h_touches}T) UP", upper_now
                    if l_touches >= 3 and last_close < lower_now:
                        return -1, f"Symmetrical Triangle ({l_touches}T) DOWN", lower_now

    return 0, None, None


def _detect_pennants(df: pd.DataFrame, window: int = 45) -> tuple[int, str | None, float | None]:
    sub = df.iloc[-window:].reset_index(drop=True)
    n = len(sub)
    if n < 18:
        return 0, None, None

    split = max(7, n // 2)
    pole = sub.iloc[:split]
    pennant = sub.iloc[split:].reset_index(drop=True)
    if len(pennant) < 10:
        return 0, None, None

    pole_open = float(pole["open"].astype(float).iloc[0])
    pole_close = float(pole["close"].astype(float).iloc[-1])
    last_close = float(pennant["close"].astype(float).iloc[-1])
    last_idx = len(pennant) - 1

    p_highs = _find_swing_points(pennant["high"], order=1)
    p_lows = _find_swing_lows(pennant["low"], order=1)

    best_ph = _find_best_trendline(pennant, p_highs, side="high", end_idx=last_idx - 1, min_touches=3)
    best_pl = _find_best_trendline(pennant, p_lows, side="low", end_idx=last_idx - 1, min_touches=3)

    if best_ph is not None and best_pl is not None:
        hx1, hy1, hx2, hy2, h_touches = best_ph
        lx1, ly1, lx2, ly2, l_touches = best_pl
        if hx2 > hx1 and lx2 > lx1 and max(hx2, lx2) < last_idx:
            h_slope = (hy2 - hy1) / float(hx2 - hx1)
            l_slope = (ly2 - ly1) / float(lx2 - lx1)
            upper_now = _line_value_at(hx1, hy1, hx2, hy2, last_idx)
            lower_now = _line_value_at(lx1, ly1, lx2, ly2, last_idx)

            if (
                pole_close > pole_open
                and h_slope < -0.02
                and l_slope > 0.02
                and h_touches >= 3
                and upper_now is not None
                and last_close > upper_now
            ):
                return 1, f"Bullish Pennant ({h_touches}T)", upper_now

            if (
                pole_close < pole_open
                and h_slope < -0.02
                and l_slope > 0.02
                and l_touches >= 3
                and lower_now is not None
                and last_close < lower_now
            ):
                return -1, f"Bearish Pennant ({l_touches}T)", lower_now

    return 0, None, None


def _detect_wedges(df: pd.DataFrame, window: int = 45) -> tuple[int, str | None, float | None]:
    sub = df.iloc[-window:].reset_index(drop=True)
    n = len(sub)
    if n < 16:
        return 0, None, None

    last_idx = n - 1
    last_close = float(sub["close"].astype(float).iloc[-1])
    highs = _find_swing_points(sub["high"], order=2)
    lows = _find_swing_lows(sub["low"], order=2)

    best_h = _find_best_trendline(sub, highs, side="high", end_idx=last_idx - 1, min_touches=3)
    best_l = _find_best_trendline(sub, lows, side="low", end_idx=last_idx - 1, min_touches=3)

    if best_h is not None and best_l is not None:
        hx1, hy1, hx2, hy2, h_touches = best_h
        lx1, ly1, lx2, ly2, l_touches = best_l
        if hx2 > hx1 and lx2 > lx1 and max(hx2, lx2) < last_idx:
            h_slope = (hy2 - hy1) / float(hx2 - hx1)
            l_slope = (ly2 - ly1) / float(lx2 - lx1)
            upper_now = _line_value_at(hx1, hy1, hx2, hy2, last_idx)
            lower_now = _line_value_at(lx1, ly1, lx2, ly2, last_idx)

            if (
                h_slope < -0.02
                and l_slope < h_slope
                and h_touches >= 3
                and upper_now is not None
                and last_close > upper_now
            ):
                return 1, f"Falling Wedge ({h_touches}T)", upper_now

            if (
                l_slope > 0.02
                and h_slope < l_slope
                and l_touches >= 3
                and lower_now is not None
                and last_close < lower_now
            ):
                return -1, f"Rising Wedge ({l_touches}T)", lower_now

    return 0, None, None


def _is_strong_closed_candle(df: pd.DataFrame, candle: pd.Series, direction: str) -> bool:
    open_p = float(candle["open"])
    close_p = float(candle["close"])
    high_p = float(candle["high"])
    low_p = float(candle["low"])

    candle_range = high_p - low_p
    body = abs(close_p - open_p)
    if candle_range <= 0 or body <= 0:
        return False

    recent_bodies = (df["close"].astype(float) - df["open"].astype(float)).abs().iloc[-16:-1]
    avg_body = float(recent_bodies.mean()) if len(recent_bodies) > 0 else body
    min_body_req = max(0.60, avg_body * 0.55)

    body_ratio = body / candle_range
    if direction == "bullish":
        return bool(close_p > open_p and body >= min_body_req and body_ratio >= 0.45)

    if direction == "bearish":
        return bool(close_p < open_p and body >= min_body_req and body_ratio >= 0.45)

    return False


def _is_overextended_spike(df: pd.DataFrame, direction: str, spike_mult: float = 3.2) -> bool:
    if len(df) < 16:
        return False

    recent_ranges = (df["high"].astype(float) - df["low"].astype(float)).iloc[-16:-1]
    avg_range = float(recent_ranges.mean()) if len(recent_ranges) > 0 else 0.0
    if avg_range <= 0:
        return False

    latest = df.iloc[-1]
    last_range = float(latest["high"]) - float(latest["low"])
    last_body = abs(float(latest["close"]) - float(latest["open"]))

    if direction == "bullish":
        three_bar_jump = float(df["close"].astype(float).iloc[-1]) - float(df["low"].astype(float).iloc[-4])
        if last_range > avg_range * spike_mult and float(latest["close"]) > float(latest["open"]):
            return True
        if last_body > avg_range * 2.6 and three_bar_jump > avg_range * 5.0:
            return True

    if direction == "bearish":
        three_bar_drop = float(df["high"].astype(float).iloc[-4]) - float(df["close"].astype(float).iloc[-1])
        if last_range > avg_range * spike_mult and float(latest["close"]) < float(latest["open"]):
            return True
        if last_body > avg_range * 2.6 and three_bar_drop > avg_range * 5.0:
            return True

    return False


def _is_choppy_wick_candle(latest: pd.Series) -> bool:
    candle_range = float(latest["high"]) - float(latest["low"])
    body = abs(float(latest["close"]) - float(latest["open"]))
    if candle_range <= 0:
        return True
    return body < (candle_range * 0.25)


def _pattern_line_broken_and_retested(
    latest: pd.Series,
    prev: pd.Series,
    break_line: float | None,
    direction: str,
    tolerance: float = 4.0,
) -> bool:
    if break_line is None or break_line <= 0:
        return False

    low_now = float(latest["low"])
    high_now = float(latest["high"])
    close_now = float(latest["close"])
    low_prev = float(prev["low"])
    high_prev = float(prev["high"])

    if direction == "bullish":
        retested = (
            abs(low_now - break_line) <= tolerance
            or abs(low_prev - break_line) <= tolerance
        )
        clean_break_hold = close_now > break_line and (close_now - break_line) <= tolerance * 1.8
        return close_now >= (break_line - tolerance * 0.5) and (retested or clean_break_hold)

    if direction == "bearish":
        retested = (
            abs(high_now - break_line) <= tolerance
            or abs(high_prev - break_line) <= tolerance
        )
        clean_break_hold = close_now < break_line and (break_line - close_now) <= tolerance * 1.8
        return close_now <= (break_line + tolerance * 0.5) and (retested or clean_break_hold)

    return False


def _in_golden_pocket(
    price: float,
    swing_low: float,
    swing_high: float,
    direction: str,
) -> bool:
    diff = swing_high - swing_low
    if diff <= 0:
        return False

    if direction == "bullish":
        gp_top = swing_high - 0.500 * diff
        gp_bottom = swing_high - 0.650 * diff
        low_bound = min(gp_bottom, gp_top) * 0.9995
        high_bound = max(gp_bottom, gp_top) * 1.0005
        return low_bound <= price <= high_bound

    if direction == "bearish":
        gp_bottom = swing_low + 0.500 * diff
        gp_top = swing_low + 0.650 * diff
        low_bound = min(gp_bottom, gp_top) * 0.9995
        high_bound = max(gp_bottom, gp_top) * 1.0005
        return low_bound <= price <= high_bound

    return False


def _golden_pocket_broken_or_pulled(
    latest: pd.Series,
    prev: pd.Series,
    swing_low: float,
    swing_high: float,
    direction: str,
) -> bool:
    diff = swing_high - swing_low
    if diff <= 0:
        return False

    entry = float(latest["close"])
    last_low = float(latest["low"])
    last_high = float(latest["high"])
    prev_low = float(prev["low"])
    prev_high = float(prev["high"])

    if direction == "bullish":
        gp_top = swing_high - 0.500 * diff
        gp_bottom = swing_high - 0.650 * diff
        low_bound = min(gp_bottom, gp_top) * 0.9990
        high_bound = max(gp_bottom, gp_top) * 1.0010
        touched_gp = (
            _in_golden_pocket(entry, swing_low, swing_high, "bullish")
            or _in_golden_pocket(last_low, swing_low, swing_high, "bullish")
            or any(low_bound <= p <= high_bound for p in (entry, last_low, prev_low))
        )
        broke_gp_up = entry > max(gp_bottom, gp_top) and min(last_low, prev_low) <= max(gp_bottom, gp_top) * 1.001
        return bool(touched_gp and broke_gp_up)

    if direction == "bearish":
        gp_bottom = swing_low + 0.500 * diff
        gp_top = swing_low + 0.650 * diff
        low_bound = min(gp_bottom, gp_top) * 0.9990
        high_bound = max(gp_bottom, gp_top) * 1.0010
        touched_gp = (
            _in_golden_pocket(entry, swing_low, swing_high, "bearish")
            or _in_golden_pocket(last_high, swing_low, swing_high, "bearish")
            or any(low_bound <= p <= high_bound for p in (entry, last_high, prev_high))
        )
        broke_gp_down = entry < min(gp_bottom, gp_top) and max(last_high, prev_high) >= min(gp_bottom, gp_top) * 0.999
        return bool(touched_gp and broke_gp_down)

    return False


def _compute_structural_sl(
    df: pd.DataFrame,
    action: str,
    entry: float,
    break_line: float | None,
    bull_ob: tuple[float, float] | None,
    bear_ob: tuple[float, float] | None,
    sl_buffer: float = 1.40,
    max_sl_points: float = 6.0,
) -> float | None:
    recent = df.iloc[-30:].reset_index(drop=True)
    window_low = float(recent["low"].tail(8).min())
    window_high = float(recent["high"].tail(8).max())
    min_safe_risk = 2.4

    if action == "BUY":
        swing_lows = [val for _, val in _find_swing_lows(recent["low"], order=2) if val < entry]
        lower_lows = [float(x) for x in recent["low"].tolist() if float(x) < entry]

        candidate_anchors: list[float] = [window_low]
        if break_line is not None and float(break_line) < entry:
            candidate_anchors.append(float(break_line))
        if swing_lows:
            deeper_sl_lows = [x for x in swing_lows if (entry - x + sl_buffer) <= max_sl_points]
            candidate_anchors.append(min(deeper_sl_lows) if deeper_sl_lows else max(swing_lows))
        if bull_ob is not None and float(bull_ob[0]) < entry:
            candidate_anchors.append(float(bull_ob[0]))

        valid_anchors = [a for a in candidate_anchors if (entry - a) >= 1.4]
        if valid_anchors:
            safe_anchors = [a for a in valid_anchors if (entry - a + sl_buffer) <= max_sl_points]
            anchor = min(safe_anchors) if safe_anchors else max(valid_anchors)
        elif lower_lows:
            anchor = min(lower_lows)
        else:
            anchor = entry - min_safe_risk

        sl = round(anchor - sl_buffer, 2)
        if (entry - sl) < min_safe_risk:
            sl = round(entry - min_safe_risk, 2)
        if sl < entry and (entry - sl) <= max_sl_points:
            return sl
        return round(entry - min(min_safe_risk, max_sl_points), 2)

    if action == "SELL":
        swing_highs = [val for _, val in _find_swing_points(recent["high"], order=2) if val > entry]
        higher_highs = [float(x) for x in recent["high"].tolist() if float(x) > entry]

        candidate_anchors: list[float] = [window_high]
        if break_line is not None and float(break_line) > entry:
            candidate_anchors.append(float(break_line))
        if swing_highs:
            higher_sl_highs = [x for x in swing_highs if (x + sl_buffer - entry) <= max_sl_points]
            candidate_anchors.append(max(higher_sl_highs) if higher_sl_highs else min(swing_highs))
        if bear_ob is not None and float(bear_ob[1]) > entry:
            candidate_anchors.append(float(bear_ob[1]))

        valid_anchors = [a for a in candidate_anchors if (a - entry) >= 1.4]
        if valid_anchors:
            safe_anchors = [a for a in valid_anchors if (a + sl_buffer - entry) <= max_sl_points]
            anchor = max(safe_anchors) if safe_anchors else min(valid_anchors)
        elif higher_highs:
            anchor = max(higher_highs)
        else:
            anchor = entry + min_safe_risk

        sl = round(anchor + sl_buffer, 2)
        if (sl - entry) < min_safe_risk:
            sl = round(entry + min_safe_risk, 2)
        if sl > entry and (sl - entry) <= max_sl_points:
            return sl
        return round(entry + min(min_safe_risk, max_sl_points), 2)

    return None


def _compute_valid_tp(
    df: pd.DataFrame,
    action: str,
    entry: float,
    risk: float,
    min_rr: float = 1.6,
    buffer: float = 0.25,
    min_tp_dist: float = 5.0,
    max_tp_dist: float = 10.5,
) -> tuple[float | None, str]:
    if risk <= 0:
        return None, ""

    required_reward = round(risk * min_rr, 2)
    if required_reward > max_tp_dist:
        return None, ""

    min_reward_dist = max(min_tp_dist, required_reward)
    capped_min_reward = min(max_tp_dist, max(min_tp_dist, min_reward_dist))
    window = df.iloc[-80:].reset_index(drop=True)
    highs = window["high"].astype(float).tolist()
    lows = window["low"].astype(float).tolist()
    closes = window["close"].astype(float).tolist()

    if action == "BUY":
        min_tp = round(entry + capped_min_reward, 2)
        swing_high = float(window["high"].max()) if len(window) > 0 else min_tp
        pattern_proj_tp = round(entry + min(max_tp_dist, max(capped_min_reward, (swing_high - entry) * 0.45)), 2)

        resistance_levels = []
        for i in range(1, len(window) - 1):
            if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]:
                lvl = float(highs[i])
                candidate_tp = round(lvl - buffer, 2)
                dist = candidate_tp - entry
                if capped_min_reward <= dist <= max_tp_dist:
                    resistance_levels.append((candidate_tp, lvl, i))

        if resistance_levels:
            tp, lvl, idx = min(resistance_levels, key=lambda item: item[0] - entry)
            if pattern_proj_tp > tp and (pattern_proj_tp - entry) <= max_tp_dist:
                tp = pattern_proj_tp
            broke_structure = any(float(closes[j]) > lvl for j in range(idx + 1, len(window)))
            note = f"Pattern/Swing Target RR>={min_rr} (BOS)" if broke_structure else f"Pattern/Swing Target RR>={min_rr}"
            return tp, note

        return max(min_tp, pattern_proj_tp), f"Swing/Breakout Target RR>={min_rr}"

    if action == "SELL":
        min_tp = round(entry - capped_min_reward, 2)
        swing_low = float(window["low"].min()) if len(window) > 0 else min_tp
        pattern_proj_tp = round(entry - min(max_tp_dist, max(capped_min_reward, (entry - swing_low) * 0.45)), 2)

        support_levels = []
        for i in range(1, len(window) - 1):
            if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]:
                lvl = float(lows[i])
                candidate_tp = round(lvl + buffer, 2)
                dist = entry - candidate_tp
                if capped_min_reward <= dist <= max_tp_dist:
                    support_levels.append((candidate_tp, lvl, i))

        if support_levels:
            tp, lvl, idx = max(support_levels, key=lambda item: entry - item[0])
            if pattern_proj_tp < tp and (entry - pattern_proj_tp) <= max_tp_dist:
                tp = pattern_proj_tp
            broke_structure = any(float(closes[j]) < lvl for j in range(idx + 1, len(window)))
            note = f"Pattern/Swing Target RR>={min_rr} (BOS)" if broke_structure else f"Pattern/Swing Target RR>={min_rr}"
            return tp, note

        return min(min_tp, pattern_proj_tp), f"Swing/Breakout Target RR>={min_rr}"

    return None, ""


def evaluate_opportunity(
    df: pd.DataFrame,
    df_4h: pd.DataFrame | None = None,
    lookback: int = 45,
    min_confirmations: int = 3,
    min_rr: float = 1.6,
    max_sl_points: float = 6.0,
    sl_buffer: float = 1.40,
    pullback_tolerance: float = 4.0,
) -> dict:
    if df is None or len(df) < max(lookback + 3, 12):
        return {"action": "HOLD", "reason": "Not enough candles"}

    closed_df = _ensure_indicators(df.iloc[:-1].reset_index(drop=True))
    if len(closed_df) < max(lookback + 2, 10):
        return {"action": "HOLD", "reason": "Not enough closed candles"}

    h4_bias = _get_h4_bias(df_4h)
    div_sig = _detect_rsi_divergence(closed_df, lookback=min(lookback, 25))

    latest = closed_df.iloc[-1]
    prev = closed_df.iloc[-2]
    prior_window = closed_df.iloc[-(lookback + 1) : -1]

    prev_swing_low = float(prior_window["low"].min())
    prev_swing_high = float(prior_window["high"].max())

    swing_low, swing_high = get_swing_range(closed_df, lookback=lookback)
    if swing_high <= swing_low or prev_swing_high <= prev_swing_low:
        return {"action": "HOLD", "reason": "Flat range"}

    fibs = fib_retracement_levels(swing_low, swing_high)
    entry = float(latest["close"])
    last_open = float(latest["open"])
    last_low = float(latest["low"])
    last_high = float(latest["high"])
    last_rsi = float(latest["rsi"])

    channel_sig = detect_channel_breakout(closed_df, window=25)
    ch_sig, ch_label, ch_line = _detect_channels(closed_df, window=lookback)
    flag_sig, flag_label, flag_line = _detect_flags(closed_df, window=lookback)
    tri_sig, tri_label, tri_line = _detect_triangles(closed_df, window=lookback)
    pen_sig, pen_label, pen_line = _detect_pennants(closed_df, window=lookback)
    wed_sig, wed_label, wed_line = _detect_wedges(closed_df, window=lookback)

    double_sig = detect_double_top_bottom(closed_df, window=30)
    hns_sig, hns_label, hns_line = _detect_head_and_shoulders(closed_df, window=max(lookback, 45))
    triple_sig, triple_label, triple_line = _detect_triple_top_bottom(closed_df, window=max(lookback, 45))
    trend_sig, trend_line = _detect_trendline_break_level(closed_df, window=lookback)

    pinbar_sig = detect_pinbar_rejection(closed_df)
    engulf_sig = int(latest["pattern"])

    recent_max_close = float(closed_df.tail(2)["close"].max())
    recent_min_close = float(closed_df.tail(2)["close"].min())
    swing_broke_up = recent_max_close > prev_swing_high and entry > prev_swing_high
    swing_broke_down = recent_min_close < prev_swing_low and entry < prev_swing_low

    bull_ob = find_order_block(closed_df, direction="bullish", lookback=lookback)
    bear_ob = find_order_block(closed_df, direction="bearish", lookback=lookback)

    near_bull_ob = (
        bull_ob is not None
        and last_low <= bull_ob[1] * 1.0005
        and last_high >= bull_ob[0] * 0.9995
    )
    near_bear_ob = (
        bear_ob is not None
        and last_high >= bear_ob[0] * 0.9995
        and last_low <= bear_ob[1] * 1.0005
    )

    bull_patterns = []
    bear_patterns = []
    bull_lines = []
    bear_lines = []

    if ch_sig == 1 or (channel_sig == 1 and trend_sig == 1) or swing_broke_up:
        bull_patterns.append(ch_label or ("Channel Break UP" if ch_sig == 1 else "Swing Break UP"))
        if ch_line is not None:
            bull_lines.append(ch_line)
    if ch_sig == -1 or (channel_sig == -1 and trend_sig == -1) or swing_broke_down:
        bear_patterns.append(ch_label or ("Channel Break DOWN" if ch_sig == -1 else "Swing Break DOWN"))
        if ch_line is not None:
            bear_lines.append(ch_line)

    if flag_sig == 1:
        bull_patterns.append(flag_label or "Bullish Flag")
        if flag_line is not None:
            bull_lines.append(flag_line)
    if flag_sig == -1:
        bear_patterns.append(flag_label or "Bearish Flag")
        if flag_line is not None:
            bear_lines.append(flag_line)

    if tri_sig == 1:
        bull_patterns.append(tri_label or "Triangle Break UP")
        if tri_line is not None:
            bull_lines.append(tri_line)
    if tri_sig == -1:
        bear_patterns.append(tri_label or "Triangle Break DOWN")
        if tri_line is not None:
            bear_lines.append(tri_line)

    if pen_sig == 1:
        bull_patterns.append(pen_label or "Bullish Pennant")
        if pen_line is not None:
            bull_lines.append(pen_line)
    if pen_sig == -1:
        bear_patterns.append(pen_label or "Bearish Pennant")
        if pen_line is not None:
            bear_lines.append(pen_line)

    if wed_sig == 1:
        bull_patterns.append(wed_label or "Falling Wedge")
        if wed_line is not None:
            bull_lines.append(wed_line)
    if wed_sig == -1:
        bear_patterns.append(wed_label or "Rising Wedge")
        if wed_line is not None:
            bear_lines.append(wed_line)

    if double_sig == 1:
        bull_patterns.append("Double Bottom")
    if double_sig == -1:
        bear_patterns.append("Double Top")

    if hns_sig == 1:
        bull_patterns.append(hns_label or "Inverse Head & Shoulders")
        if hns_line is not None:
            bull_lines.append(hns_line)
    if hns_sig == -1:
        bear_patterns.append(hns_label or "Head & Shoulders")
        if hns_line is not None:
            bear_lines.append(hns_line)

    if triple_sig == 1:
        bull_patterns.append(triple_label or "Triple Bottom")
        if triple_line is not None:
            bull_lines.append(triple_line)
    if triple_sig == -1:
        bear_patterns.append(triple_label or "Triple Top")
        if triple_line is not None:
            bear_lines.append(triple_line)

    if trend_sig == 1:
        bull_patterns.append("Trendline (3T+) Break UP")
        if trend_line is not None:
            bull_lines.append(trend_line)
    if trend_sig == -1:
        bear_patterns.append("Trendline (3T+) Break DOWN")
        if trend_line is not None:
            bear_lines.append(trend_line)

    bull_break_line = max(bull_lines) if bull_lines else (trend_line if trend_sig == 1 else ch_line)
    bear_break_line = min(bear_lines) if bear_lines else (trend_line if trend_sig == -1 else ch_line)

    bull_line_ok = _pattern_line_broken_and_retested(
        latest, prev, bull_break_line, "bullish", tolerance=pullback_tolerance
    )
    bear_line_ok = _pattern_line_broken_and_retested(
        latest, prev, bear_break_line, "bearish", tolerance=pullback_tolerance
    )

    bull_gp_ok = _golden_pocket_broken_or_pulled(latest, prev, swing_low, swing_high, "bullish")
    bear_gp_ok = _golden_pocket_broken_or_pulled(latest, prev, swing_low, swing_high, "bearish")

    bull_zone_ok = bool(bull_line_ok or bull_gp_ok or near_bull_ob)
    bear_zone_ok = bool(bear_line_ok or bear_gp_ok or near_bear_ob)

    choppy_candle = _is_choppy_wick_candle(latest)
    strong_bull_closed = _is_strong_closed_candle(closed_df, latest, "bullish")
    strong_bear_closed = _is_strong_closed_candle(closed_df, latest, "bearish")

    bull_not_overbought = last_rsi <= 82.0 and not _is_overextended_spike(closed_df, "bullish") and not choppy_candle
    bear_not_oversold = last_rsi >= 18.0 and not _is_overextended_spike(closed_df, "bearish") and not choppy_candle

    bull_entry_confirm = (
        strong_bull_closed
        and bull_not_overbought
        and (
            engulf_sig == 1
            or pinbar_sig == 1
            or bull_line_ok
            or bull_gp_ok
            or near_bull_ob
        )
    )
    bear_entry_confirm = (
        strong_bear_closed
        and bear_not_oversold
        and (
            engulf_sig == -1
            or pinbar_sig == -1
            or bear_line_ok
            or bear_gp_ok
            or near_bear_ob
        )
    )

    ema_fast_now = float(latest["ema_fast"])
    ema_slow_now = float(latest["ema_slow"])
    ema_fast_prev = float(prev["ema_fast"])

    ema_bull = entry > ema_fast_now and ema_fast_now >= ema_fast_prev and ema_fast_now >= ema_slow_now * 0.9990
    ema_bear = entry < ema_fast_now and ema_fast_now <= ema_fast_prev and ema_fast_now <= ema_slow_now * 1.0010

    rsi_bull = float(latest["rsi"]) > 48.0 or div_sig == 1
    rsi_bear = float(latest["rsi"]) < 52.0 or div_sig == -1

    recent_local_high = float(closed_df["high"].astype(float).tail(6).max())
    recent_local_low = float(closed_df["low"].astype(float).tail(6).min())
    buying_at_top_wick = entry >= (recent_local_high - 0.55) and not bull_gp_ok and not bull_line_ok and not strong_bull_closed
    selling_at_bottom_wick = entry <= (recent_local_low + 0.55) and not bear_gp_ok and not bear_line_ok and not strong_bear_closed

    bull_score = (
        (1 if len(bull_patterns) > 0 else 0)
        + (1 if bull_zone_ok else 0)
        + (1 if bull_entry_confirm else 0)
        + (1 if ema_bull else 0)
        + (1 if (rsi_bull or near_bull_ob or div_sig == 1 or bull_gp_ok) else 0)
    )

    bear_score = (
        (1 if len(bear_patterns) > 0 else 0)
        + (1 if bear_zone_ok else 0)
        + (1 if bear_entry_confirm else 0)
        + (1 if ema_bear else 0)
        + (1 if (rsi_bear or near_bear_ob or div_sig == -1 or bear_gp_ok) else 0)
    )

    strong_bear_drop = _is_overextended_spike(closed_df, "bearish") or (
        ema_fast_now < ema_slow_now and entry < ema_slow_now and not ema_bull
    )
    strong_bull_push = _is_overextended_spike(closed_df, "bullish") or (
        ema_fast_now > ema_slow_now and entry > ema_slow_now and not ema_bear
    )

    fake_buy_trap = (
        strong_bear_drop
        or buying_at_top_wick
        or (div_sig == -1 and bear_score >= 4 and entry < last_open)
    )
    fake_sell_trap = (
        strong_bull_push
        or selling_at_bottom_wick
        or (div_sig == 1 and bull_score >= 4 and entry > last_open)
    )

    effective_min_conf = max(3, min(min_confirmations, 5))

    buy_reversal_override = (
        h4_bias == -1
        and ema_bull
        and strong_bull_closed
        and bull_entry_confirm
        and (bull_line_ok or bull_gp_ok or near_bull_ob)
        and len(bull_patterns) > 0
        and bull_score >= max(4, effective_min_conf)
        and not buying_at_top_wick
    )
    sell_breakdown_override = (
        h4_bias == 1
        and ema_bear
        and strong_bear_closed
        and bear_entry_confirm
        and (bear_line_ok or bear_gp_ok or near_bear_ob)
        and len(bear_patterns) > 0
        and bear_score >= max(4, effective_min_conf)
        and not selling_at_bottom_wick
    )
    h4_allows_buy = (h4_bias != -1) or buy_reversal_override
    h4_allows_sell = (h4_bias != 1) or sell_breakdown_override

    can_buy = (
        h4_allows_buy
        and ema_bull
        and strong_bull_closed
        and not fake_buy_trap
        and bull_entry_confirm
        and len(bull_patterns) > 0
        and bull_score >= effective_min_conf
    )
    can_sell = (
        h4_allows_sell
        and ema_bear
        and strong_bear_closed
        and not fake_sell_trap
        and bear_entry_confirm
        and len(bear_patterns) > 0
        and bear_score >= effective_min_conf
    )

    if can_buy and can_sell:
        if bear_score > bull_score and bear_entry_confirm:
            can_buy = False
        elif bull_score > bear_score and bull_entry_confirm:
            can_sell = False
        elif h4_bias == 1 and not sell_breakdown_override:
            can_sell = False
        elif h4_bias == -1 and not buy_reversal_override:
            can_buy = False
        else:
            can_buy = False
            can_sell = False

    if can_buy:
        sl = _compute_structural_sl(
            closed_df,
            action="BUY",
            entry=entry,
            break_line=bull_break_line,
            bull_ob=bull_ob,
            bear_ob=bear_ob,
            sl_buffer=sl_buffer,
            max_sl_points=max_sl_points,
        )
        if sl is not None:
            risk = round(entry - sl, 2)
            tp, tp_note = _compute_valid_tp(
                closed_df,
                action="BUY",
                entry=entry,
                risk=risk,
                min_rr=min_rr,
                min_tp_dist=5.0,
                max_tp_dist=10.5,
            )
            if tp is not None:
                reasons = [f"ClosedPattern UP ({', '.join(bull_patterns[:3])})"]
                if bull_line_ok and bull_gp_ok:
                    reasons.append("LineBreak/Retest + Fib Golden Pocket")
                elif bull_line_ok:
                    reasons.append("LineBreak/Retest")
                elif bull_gp_ok:
                    reasons.append("Fib Golden/Pullback Zone")
                if bull_entry_confirm:
                    reasons.append("Strong Bullish Closed Candle")
                if ema_bull:
                    reasons.append("EMA Trend UP")
                if div_sig == 1:
                    reasons.append("Bullish RSI Divergence")
                elif rsi_bull:
                    reasons.append("RSI Momentum UP")
                if near_bull_ob:
                    reasons.append("Near Bullish OB")

                reasons.append(f"SL: Below Support/OB (-{sl_buffer})")
                reasons.append(f"TP: {tp_note}")
                h4_label = "4H:1" if h4_bias == 1 else f"4H:{h4_bias}-BuyRev"
                return {
                    "action": "BUY",
                    "entry": round(entry, 2),
                    "sl": sl,
                    "tp": tp,
                    "confidence": bull_score,
                    "reason": f"BUY ({bull_score}/5, {h4_label}, StrongBullClose): " + ", ".join(reasons),
                    "fibs": fibs,
                }

    if can_sell:
        sl = _compute_structural_sl(
            closed_df,
            action="SELL",
            entry=entry,
            break_line=bear_break_line,
            bull_ob=bull_ob,
            bear_ob=bear_ob,
            sl_buffer=sl_buffer,
            max_sl_points=max_sl_points,
        )
        if sl is not None:
            risk = round(sl - entry, 2)
            tp, tp_note = _compute_valid_tp(
                closed_df,
                action="SELL",
                entry=entry,
                risk=risk,
                min_rr=min_rr,
                min_tp_dist=5.0,
                max_tp_dist=10.5,
            )
            if tp is not None:
                reasons = [f"ClosedPattern DOWN ({', '.join(bear_patterns[:3])})"]
                if bear_line_ok and bear_gp_ok:
                    reasons.append("LineBreak/Retest + Fib Golden Pocket")
                elif bear_line_ok:
                    reasons.append("LineBreak/Retest")
                elif bear_gp_ok:
                    reasons.append("Fib Golden/Pullback Zone")
                if bear_entry_confirm:
                    reasons.append("Strong Bearish Closed Candle")
                if ema_bear:
                    reasons.append("EMA Trend DOWN")
                if div_sig == -1:
                    reasons.append("Bearish RSI Divergence")
                elif rsi_bear:
                    reasons.append("RSI Momentum DOWN")
                if near_bear_ob:
                    reasons.append("Near Bearish OB")

                reasons.append(f"SL: Above Resistance/OB (+{sl_buffer})")
                reasons.append(f"TP: {tp_note}")
                h4_label = "4H:-1" if h4_bias == -1 else f"4H:{h4_bias}-SellConf"
                return {
                    "action": "SELL",
                    "entry": round(entry, 2),
                    "sl": sl,
                    "tp": tp,
                    "confidence": bear_score,
                    "reason": f"SELL ({bear_score}/5, {h4_label}, StrongBearClose): " + ", ".join(reasons),
                    "fibs": fibs,
                }

    block_tags = []
    if not strong_bull_closed and not strong_bear_closed:
        block_tags.append("NoStrongClose")
    elif not strong_bull_closed and bull_score >= effective_min_conf:
        block_tags.append("NoStrongBullClose")
    elif not strong_bear_closed and bear_score >= effective_min_conf:
        block_tags.append("NoStrongBearClose")

    if not ema_bull and bull_score >= effective_min_conf:
        block_tags.append("NoEMA_Bull")
    if not ema_bear and bear_score >= effective_min_conf:
        block_tags.append("NoEMA_Bear")

    if fake_buy_trap and bull_score >= effective_min_conf:
        block_tags.append("BuyTrap")
    if fake_sell_trap and bear_score >= effective_min_conf:
        block_tags.append("SellTrap")

    if h4_bias == -1 and bull_score >= effective_min_conf and not buy_reversal_override:
        block_tags.append("4H_Blocks_BUY")
    if h4_bias == 1 and bear_score >= effective_min_conf and not sell_breakdown_override:
        block_tags.append("4H_Blocks_SELL")

    if bear_score >= effective_min_conf and not can_sell:
        if not sell_breakdown_override and h4_bias == 1 and "4H_Blocks_SELL" not in block_tags:
            block_tags.append("4H_Blocks_SELL")
        elif selling_at_bottom_wick and "BottomWick" not in block_tags:
            block_tags.append("BottomWick")
        elif strong_bull_push and "BullPush" not in block_tags:
            block_tags.append("BullPush")
        elif not bear_entry_confirm and "NoBearConfirm" not in block_tags:
            block_tags.append("NoBearConfirm")

    if bull_score >= effective_min_conf and not can_buy:
        if buying_at_top_wick and "TopWick" not in block_tags:
            block_tags.append("TopWick")
        elif strong_bear_drop and "BearDrop" not in block_tags:
            block_tags.append("BearDrop")
        elif not bull_entry_confirm and "NoBullConfirm" not in block_tags:
            block_tags.append("NoBullConfirm")

    tag_str = f" Why:{'|'.join(block_tags)}" if block_tags else ""

    hold_reason = (
        f"HOLD [4H:{h4_bias}, Div:{div_sig}, BullC:{strong_bull_closed}, BearC:{strong_bear_closed}{tag_str}] "
        f"(B_pat:{len(bull_patterns)}, B_line:{bull_line_ok}, B_gp:{bull_gp_ok}, B_sc:{bull_score} | "
        f"S_pat:{len(bear_patterns)}, S_line:{bear_line_ok}, S_gp:{bear_gp_ok}, S_sc:{bear_score})"
    )
    return {"action": "HOLD", "reason": hold_reason, "fibs": fibs}