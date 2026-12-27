import datetime
import MetaTrader5 as mt5


def has_open_position(symbol: str, magic_number: int | None = None) -> bool:
    positions = mt5.positions_get(symbol=symbol)
    if not positions:
        return False
    if magic_number is None:
        return True
    return any(getattr(pos, "magic", None) == magic_number for pos in positions)


def get_today_realized_pnl(symbol: str | None = None, magic_number: int | None = None) -> float:
    now = datetime.datetime.now()
    start_of_day = datetime.datetime(now.year, now.month, now.day, 0, 0, 0)
    deals = mt5.history_deals_get(start_of_day, now)
    if not deals:
        return 0.0
    total = 0.0
    for deal in deals:
        if symbol is not None and getattr(deal, "symbol", "") != symbol:
            continue
        if magic_number is not None and getattr(deal, "magic", 0) != magic_number:
            continue
        total += float(deal.profit) + float(deal.swap) + float(deal.commission)
    return total


def _normalize_lot(symbol_info, desired_lot: float) -> float:
    """
    Desired lot size එක symbol එකේ volume_step, volume_min, volume_max වලට
    ගැළපෙන පරිදි පිරිසිදු කර ලබා දෙයි.
    """
    step = float(getattr(symbol_info, "volume_step", 0.01) or 0.01)
    min_lot = float(getattr(symbol_info, "volume_min", 0.01) or 0.01)
    max_lot = float(getattr(symbol_info, "volume_max", 100.0) or 100.0)

    if step <= 0:
        step = 0.01

    lots = round(float(desired_lot) / step) * step
    lots = max(min_lot, min(max_lot, lots))
    return round(lots, 2)


def calculate_lot_size(symbol: str, entry_price: float, sl_price: float, risk_percent: float = 1.0) -> float:
    account_info = mt5.account_info()
    symbol_info = mt5.symbol_info(symbol)
    if account_info is None or symbol_info is None:
        return 0.0

    risk_amount = float(account_info.balance) * (risk_percent / 100.0)
    price_distance = abs(float(entry_price) - float(sl_price))
    if price_distance <= 0:
        return 0.0

    tick_value = float(symbol_info.trade_tick_value)
    tick_size = float(symbol_info.trade_tick_size)
    if tick_value <= 0 or tick_size <= 0:
        return float(symbol_info.volume_min)

    loss_per_lot = (price_distance / tick_size) * tick_value
    if loss_per_lot <= 0:
        return float(symbol_info.volume_min)

    raw_lot = risk_amount / loss_per_lot
    return _normalize_lot(symbol_info, raw_lot)


def get_filling_mode(symbol_info):
    if symbol_info is not None:
        mode = getattr(symbol_info, "filling_mode", 0)
        if mode & 2:
            return mt5.ORDER_FILLING_IOC
        if mode & 1:
            return mt5.ORDER_FILLING_FOK
    return mt5.ORDER_FILLING_IOC


def _modify_position_sl(pos, new_sl: float, digits: int) -> tuple[bool, str]:
    new_sl = round(float(new_sl), digits)
    current_sl = round(float(pos.sl), digits)
    current_tp = round(float(pos.tp), digits)

    if abs(new_sl - current_sl) < (10 ** (-digits)):
        return False, "SL unchanged"

    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "symbol": pos.symbol,
        "position": pos.ticket,
        "sl": new_sl,
        "tp": current_tp,
        "magic": pos.magic,
    }
    res = mt5.order_send(request)
    if res is None:
        return False, f"order_send returned None: {mt5.last_error()}"
    if res.retcode != mt5.TRADE_RETCODE_DONE:
        return False, f"SL modify failed retcode={res.retcode}, comment={res.comment}"
    return True, f"ticket={pos.ticket} SL updated: {current_sl} -> {new_sl}"


def manage_open_positions(
    symbol: str,
    magic_number: int = 20261205,
    be_trigger_ratio: float = 0.50,
    tp_lock_ratio: float = 0.75,
    profit_lock_ratio: float = 0.45,
) -> list[str]:
    """
    Open positions පරීක්ෂා කර:
    1) Price එක TP දුරින් be_trigger_ratio (උදා: 50%) ගිය විට SL -> Entry (Break-Even) කරයි.
    2) Price එක TP දුරින් tp_lock_ratio (උදා: 75%, TP ළඟටම) ගිය විට SL -> Entry + profit_lock_ratio * tp_dist
       (නැත්නම් trailing profit) ලෙස lock කර TP ළඟින් reversal වුණත් profit එක ආරක්ෂා කරයි.
    """
    messages: list[str] = []
    positions = mt5.positions_get(symbol=symbol)
    if not positions:
        return messages

    symbol_info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if symbol_info is None or tick is None:
        return messages

    digits = int(symbol_info.digits)
    min_stop_dist = float(getattr(symbol_info, "trade_stops_level", 0) or 0) * float(symbol_info.point or 0.01)

    for pos in positions:
        if pos.magic != magic_number:
            continue

        entry = float(pos.price_open)
        tp = float(pos.tp)
        current_sl = float(pos.sl)

        if pos.type == mt5.ORDER_TYPE_BUY:
            current_price = float(tick.bid)
            if tp <= entry:
                continue
            total_tp_dist = tp - entry
            current_gain = current_price - entry
            if total_tp_dist <= 0 or current_gain <= 0:
                continue

            progress = current_gain / total_tp_dist
            desired_sl: float | None = None
            tag = ""

            if progress >= tp_lock_ratio:
                lock_level = entry + (total_tp_dist * profit_lock_ratio)
                trail_level = current_price - max(total_tp_dist * 0.25, min_stop_dist + 0.2)
                candidate = max(lock_level, trail_level)
                if candidate < (current_price - min_stop_dist):
                    desired_sl = candidate
                    tag = "TP-PROXIMITY LOCK"
            elif progress >= be_trigger_ratio:
                candidate = entry + 0.05
                if candidate < (current_price - min_stop_dist):
                    desired_sl = candidate
                    tag = "BREAK-EVEN"

            if desired_sl is not None and desired_sl > current_sl:
                ok, info = _modify_position_sl(pos, desired_sl, digits)
                if ok:
                    messages.append(f"[{tag}] {info} (gain={current_gain:.2f}/{total_tp_dist:.2f})")

        elif pos.type == mt5.ORDER_TYPE_SELL:
            current_price = float(tick.ask)
            if tp >= entry:
                continue
            total_tp_dist = entry - tp
            current_gain = entry - current_price
            if total_tp_dist <= 0 or current_gain <= 0:
                continue

            progress = current_gain / total_tp_dist
            desired_sl = None
            tag = ""

            if progress >= tp_lock_ratio:
                lock_level = entry - (total_tp_dist * profit_lock_ratio)
                trail_level = current_price + max(total_tp_dist * 0.25, min_stop_dist + 0.2)
                candidate = min(lock_level, trail_level)
                if candidate > (current_price + min_stop_dist):
                    desired_sl = candidate
                    tag = "TP-PROXIMITY LOCK"
            elif progress >= be_trigger_ratio:
                candidate = entry - 0.05
                if candidate > (current_price + min_stop_dist):
                    desired_sl = candidate
                    tag = "BREAK-EVEN"

            if desired_sl is not None and (current_sl == 0.0 or desired_sl < current_sl):
                ok, info = _modify_position_sl(pos, desired_sl, digits)
                if ok:
                    messages.append(f"[{tag}] {info} (gain={current_gain:.2f}/{total_tp_dist:.2f})")

    return messages


def execute_trade(
    symbol: str,
    action: str,
    sl_price: float,
    tp_price: float,
    risk_percent: float = 1.0,
    max_daily_loss_percent: float = 3.0,
    magic_number: int = 20261205,
    fixed_lot: float | None = None,
    daily_profit_target_usd: float | None = 25.0,
) -> dict:
    if action not in ("BUY", "SELL"):
        return {"ok": False, "message": "Invalid action"}

    if has_open_position(symbol, magic_number=magic_number):
        return {"ok": False, "message": f"Open position already exists on {symbol}"}

    account_info = mt5.account_info()
    symbol_info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)

    if account_info is None or symbol_info is None or tick is None:
        return {"ok": False, "message": "Failed to fetch account/symbol/tick info"}

    today_pnl = get_today_realized_pnl(symbol=symbol, magic_number=magic_number)

    if daily_profit_target_usd is not None and daily_profit_target_usd > 0:
        if today_pnl >= float(daily_profit_target_usd):
            return {
                "ok": False,
                "message": f"Daily profit target reached (${today_pnl:.2f} >= ${daily_profit_target_usd:.2f}).",
            }

    max_daily_loss = -(float(account_info.balance) * (max_daily_loss_percent / 100.0))
    if today_pnl <= max_daily_loss:
        return {"ok": False, "message": "Daily max loss limit reached. Trading paused for today."}

    digits = int(symbol_info.digits)
    if action == "BUY":
        order_type = mt5.ORDER_TYPE_BUY
        price = float(tick.ask)
        sl = round(float(sl_price), digits)
        tp = round(float(tp_price), digits)
        if sl >= price or tp <= price:
            return {"ok": False, "message": f"Invalid BUY SL/TP relative to ask {price} (SL={sl}, TP={tp})"}
    else:
        order_type = mt5.ORDER_TYPE_SELL
        price = float(tick.bid)
        sl = round(float(sl_price), digits)
        tp = round(float(tp_price), digits)
        if sl <= price or tp >= price:
            return {"ok": False, "message": f"Invalid SELL SL/TP relative to bid {price} (SL={sl}, TP={tp})"}

    if fixed_lot is not None and fixed_lot > 0:
        lots = _normalize_lot(symbol_info, fixed_lot)
    else:
        lots = calculate_lot_size(symbol=symbol, entry_price=price, sl_price=sl, risk_percent=risk_percent)

    if lots <= 0:
        return {"ok": False, "message": "Calculated lot size is invalid"}

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lots,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": 20,
        "magic": magic_number,
        "comment": "XM_Auto_Bot",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": get_filling_mode(symbol_info),
    }

    result = mt5.order_send(request)
    if result is None:
        return {"ok": False, "message": f"order_send returned None: {mt5.last_error()}"}

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        return {"ok": False, "message": f"Order failed. retcode={result.retcode}, comment={result.comment}"}

    return {
        "ok": True,
        "message": f"{action} executed: {lots} lot(s) @ {price}, SL={sl}, TP={tp}, ticket={result.order}",
    }