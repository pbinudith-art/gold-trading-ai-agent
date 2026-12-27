import datetime
import os
import re
import subprocess
from pathlib import Path
import MetaTrader5 as mt5


LOG_FILE = Path(__file__).resolve().parent / "trade_log.txt"


def _open_in_notepad() -> None:
    """
    trade_log.txt file එක update වූ පසු Notepad window එක open කර පෙන්වයි.
    """
    try:
        subprocess.Popen(["notepad.exe", str(LOG_FILE)])
    except Exception:
        pass


def _append_line(text: str, open_notepad: bool = False) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())
    if open_notepad:
        _open_in_notepad()


def log_trade_opened(
    ticket: int,
    symbol: str,
    action: str,
    lot: float,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    reason: str,
    open_notepad: bool = False,
) -> None:
    opened_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    block = (
        "=" * 68 + "\n"
        f"TRADE OPENED | Ticket: #{ticket} | {action} {lot} {symbol}\n"
        f"  Time          : {opened_at}\n"
        f"  Entry Price   : {entry_price}\n"
        f"  SL / TP       : SL = {sl_price} | TP = {tp_price}\n"
        f"  Confirmations : {reason}\n"
        f"  Status        : OPEN"
    )
    _append_line(block, open_notepad=open_notepad)


def _find_entry_price_for_position(
    existing_text: str,
    pos_id: int,
    deals: list,
    order_tickets: set[int] | None = None,
) -> float | None:
    for d in deals:
        if int(getattr(d, "position_id", 0)) == pos_id and int(getattr(d, "entry", -1)) == mt5.DEAL_ENTRY_IN:
            return float(d.price)

    for d in deals:
        if int(getattr(d, "order", 0)) == pos_id and int(getattr(d, "entry", -1)) == mt5.DEAL_ENTRY_IN:
            return float(d.price)

    candidate_ids = [pos_id]
    if order_tickets:
        for t in sorted(order_tickets):
            if t > 0 and t not in candidate_ids:
                candidate_ids.append(t)

    for cid in candidate_ids:
        pattern = rf"Ticket:\s*#{cid}\b.*?Entry Price\s*:\s*([0-9]+(?:\.[0-9]+)?)"
        match = re.search(pattern, existing_text, flags=re.DOTALL)
        if match:
            return float(match.group(1))
    return None


def _find_side_for_position(
    existing_text: str,
    pos_id: int,
    deals: list,
    order_tickets: set[int] | None = None,
) -> str | None:
    for d in deals:
        if int(getattr(d, "position_id", 0)) == pos_id and int(getattr(d, "entry", -1)) == mt5.DEAL_ENTRY_IN:
            dtype = int(getattr(d, "type", -1))
            if dtype == mt5.DEAL_TYPE_BUY:
                return "BUY"
            if dtype == mt5.DEAL_TYPE_SELL:
                return "SELL"

    candidate_ids = [pos_id]
    if order_tickets:
        for t in sorted(order_tickets):
            if t > 0 and t not in candidate_ids:
                candidate_ids.append(t)

    for cid in candidate_ids:
        match = re.search(rf"Ticket:\s*#{cid}\b[^\n]*\|\s*(BUY|SELL)\b", existing_text)
        if match:
            return match.group(1)
    return None


def _mark_ticket_closed_in_text(text: str, candidate_ids: list[int]) -> str:
    """
    අදාළ Ticket එකේ 'Status        : OPEN' පේළිය 'Status        : CLOSED' ලෙස update කරයි.
    """
    for cid in candidate_ids:
        pattern = rf"(Ticket:\s*#{cid}\b.*?\n\s*Status\s*:\s*)OPEN\b"
        new_text, count = re.subn(pattern, r"\1CLOSED", text, count=1, flags=re.DOTALL)
        if count > 0:
            return new_text
    return text


def sync_closed_trades(
    symbol: str | None = None,
    lookback_hours: int = 24,
    open_notepad: bool = False,
) -> None:
    """
    Close වූ trades වල වේලාව, Entry -> Close price movement, Dollar Profit/Loss
    සහ result එක trade_log.txt file එකට save කරයි.
    """
    if not LOG_FILE.exists():
        return

    existing_text = LOG_FILE.read_text(encoding="utf-8")

    now = datetime.datetime.now()
    start_time = now - datetime.timedelta(hours=lookback_hours)
    end_time = now + datetime.timedelta(hours=24)
    deals = mt5.history_deals_get(start_time, end_time)
    if not deals:
        return

    target_symbol = symbol.strip().upper() if symbol else None
    closed_by_pos: dict[int, list] = {}
    order_tickets_by_pos: dict[int, set[int]] = {}

    for d in deals:
        d_sym = str(getattr(d, "symbol", "") or "").strip().upper()
        if target_symbol and d_sym != target_symbol:
            continue

        pos_id = int(getattr(d, "position_id", 0) or getattr(d, "order", 0))
        if pos_id <= 0:
            continue

        order_id = int(getattr(d, "order", 0) or getattr(d, "ticket", 0))
        if order_id > 0:
            order_tickets_by_pos.setdefault(pos_id, set()).add(order_id)

        deal_entry = int(getattr(d, "entry", -1))
        if deal_entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_INOUT):
            closed_by_pos.setdefault(pos_id, []).append(d)

    any_updated = False
    for pos_id, pos_deals in closed_by_pos.items():
        marker = f"PositionID: {pos_id}"
        if marker in existing_text:
            continue

        total_pnl = sum(
            float(getattr(d, "profit", 0.0))
            + float(getattr(d, "swap", 0.0))
            + float(getattr(d, "commission", 0.0))
            for d in pos_deals
        )
        last_deal = max(pos_deals, key=lambda x: int(getattr(x, "time", 0)))
        close_time_str = datetime.datetime.fromtimestamp(int(last_deal.time)).strftime("%Y-%m-%d %H:%M:%S")
        close_price = float(last_deal.price)
        deal_symbol = str(getattr(last_deal, "symbol", "") or symbol or "")
        close_ticket = int(getattr(last_deal, "order", 0) or getattr(last_deal, "ticket", 0))

        order_tickets = order_tickets_by_pos.get(pos_id)
        entry_price = _find_entry_price_for_position(
            existing_text=existing_text,
            pos_id=pos_id,
            deals=list(deals),
            order_tickets=order_tickets,
        )
        side = _find_side_for_position(
            existing_text=existing_text,
            pos_id=pos_id,
            deals=list(deals),
            order_tickets=order_tickets,
        )

        if entry_price is not None and entry_price > 0:
            if side == "SELL":
                price_diff = entry_price - close_price
            else:
                price_diff = close_price - entry_price
            diff_sign = "+" if price_diff > 0 else ""
            price_move_text = f"{entry_price} -> {close_price} ({diff_sign}{price_diff:.2f})"
        else:
            price_move_text = f"Close: {close_price}"

        pnl_sign = "+" if total_pnl > 0 else ("-" if total_pnl < 0 else "")
        pnl_formatted = f"{pnl_sign}${abs(total_pnl):.2f}"

        if total_pnl > 0:
            outcome = "PROFIT"
        elif total_pnl < 0:
            outcome = "LOSS"
        else:
            outcome = "BREAKEVEN"

        closed_block = (
            f"  ------------------------------------------------------------------\n"
            f"  TRADE CLOSED  | {marker} | CloseTicket: #{close_ticket} | Symbol: {deal_symbol}\n"
            f"  Closed Time   : {close_time_str}\n"
            f"  Price Move    : {price_move_text}\n"
            f"  Dollar P/L    : {pnl_formatted}\n"
            f"  Result        : {outcome}\n"
            + "=" * 68
        )

        # OPEN status එක CLOSED බවට update කිරීම
        candidate_ids = [pos_id]
        if order_tickets:
            candidate_ids.extend(sorted(t for t in order_tickets if t > 0 and t != pos_id))
        existing_text = _mark_ticket_closed_in_text(existing_text, candidate_ids)

        existing_text = existing_text.rstrip() + "\n" + closed_block + "\n"
        any_updated = True

    if any_updated:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            f.write(existing_text)
            f.flush()
            os.fsync(f.fileno())
        if open_notepad:
            _open_in_notepad()