# -*- coding: utf-8 -*-
"""가상 시드머니 모의투자(Paper Trading) 엔진.

SQLite에 가상 계좌·보유 종목·매매 이력을 영구 저장하며,
원화(KRW) / 달러(USD) 통화를 환율(KRW=X) 기준으로 자동 환산해
실시간 평가손익과 실현손익을 계산합니다.
"""

from datetime import datetime
import math

DEFAULT_INITIAL_CASH = 30_000_000.0
DEFAULT_USD_KRW = 1350.0
DEFAULT_FX_RATES = {
    "KRW": 1.0,
    "USD": 1350.0,
    "JPY": 9.0,
    "HKD": 173.0,
    "GBP": 1750.0,
    "CAD": 980.0,
    "EUR": 1480.0,
}
FEE_RATE = 0.001  # 편도 수수료 0.10% (10bp)


def init_paper_tables(connection):
    """모의투자 계좌·보유 종목·거래 내역 테이블을 생성합니다."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_account (
            id            INTEGER PRIMARY KEY CHECK (id = 1),
            initial_cash  REAL NOT NULL,
            cash          REAL NOT NULL,
            realized_pnl  REAL NOT NULL DEFAULT 0.0,
            updated_at    TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_positions (
            symbol          TEXT PRIMARY KEY,
            name            TEXT NOT NULL,
            currency        TEXT NOT NULL DEFAULT 'KRW',
            quantity        REAL NOT NULL,
            avg_price       REAL NOT NULL,
            avg_cost_krw    REAL NOT NULL,
            updated_at      TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_trades (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp    TEXT NOT NULL,
            symbol       TEXT NOT NULL,
            name         TEXT NOT NULL,
            side         TEXT NOT NULL,
            quantity     REAL NOT NULL,
            price        REAL NOT NULL,
            currency     TEXT NOT NULL,
            fx_rate      REAL NOT NULL,
            amount_krw   REAL NOT NULL,
            fee_krw      REAL NOT NULL,
            realized_pnl REAL,
            memo         TEXT,
            ai_score     REAL,
            ai_signal    TEXT,
            order_type   TEXT DEFAULT 'market'
        )
        """
    )
    trade_cols = {row[1] for row in connection.execute("PRAGMA table_info(paper_trades)")}
    for col_name, col_def in (
        ("memo", "TEXT"),
        ("ai_score", "REAL"),
        ("ai_signal", "TEXT"),
        ("order_type", "TEXT DEFAULT 'market'"),
    ):
        if col_name not in trade_cols:
            connection.execute(f"ALTER TABLE paper_trades ADD COLUMN {col_name} {col_def}")

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_equity_history (
            date             TEXT PRIMARY KEY,
            total_equity     REAL NOT NULL,
            cash             REAL NOT NULL,
            market_value_krw REAL NOT NULL,
            total_pnl        REAL NOT NULL,
            total_return_pct REAL NOT NULL,
            updated_at       TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_pending_orders (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at   TEXT NOT NULL,
            symbol       TEXT NOT NULL,
            name         TEXT NOT NULL,
            side         TEXT NOT NULL,
            trigger_type TEXT NOT NULL,
            target_price REAL NOT NULL,
            quantity     REAL NOT NULL,
            currency     TEXT NOT NULL DEFAULT 'KRW',
            memo         TEXT,
            status       TEXT NOT NULL DEFAULT 'open',
            filled_at    TEXT,
            filled_price REAL,
            trade_id     INTEGER
        )
        """
    )
    row = connection.execute("SELECT id FROM paper_account WHERE id = 1").fetchone()
    if not row:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        today = now[:10]
        connection.execute(
            """
            INSERT INTO paper_account (id, initial_cash, cash, realized_pnl, updated_at)
            VALUES (1, ?, ?, 0.0, ?)
            """,
            (DEFAULT_INITIAL_CASH, DEFAULT_INITIAL_CASH, now),
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO paper_equity_history
            (date, total_equity, cash, market_value_krw, total_pnl, total_return_pct, updated_at)
            VALUES (?, ?, ?, 0.0, 0.0, 0.0, ?)
            """,
            (today, DEFAULT_INITIAL_CASH, DEFAULT_INITIAL_CASH, now),
        )
    connection.commit()


def _fx_multiplier(currency, fx_rates=None):
    """통화별 KRW 환산 배수를 반환합니다. 숫자(float)가 전달되면 USD 환율로 해석합니다."""
    cur = (currency or "KRW").upper()
    if cur == "KRW":
        return 1.0
    if isinstance(fx_rates, dict):
        rate = fx_rates.get(cur)
        if rate is not None:
            rate = float(rate)
            if math.isfinite(rate) and rate > 0:
                return rate
        return DEFAULT_FX_RATES.get(cur, DEFAULT_USD_KRW)
    if cur == "USD" and fx_rates is not None:
        rate = float(fx_rates)
        if math.isfinite(rate) and rate > 0:
            return rate
    return DEFAULT_FX_RATES.get(cur, DEFAULT_USD_KRW)


def reset_account(connection, initial_cash=DEFAULT_INITIAL_CASH):
    """가상 계좌를 초기화하고 보유 포지션과 거래 이력을 비웁니다."""
    init_paper_tables(connection)
    initial_cash = float(initial_cash)
    if not math.isfinite(initial_cash) or initial_cash < 100_000 or initial_cash > 10_000_000_000:
        raise ValueError("초기 시드머니는 10만원 이상 100억원 이하로 입력하세요.")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not connection.in_transaction:
        connection.execute("BEGIN IMMEDIATE")
    try:
        connection.execute("DELETE FROM paper_positions")
        connection.execute("DELETE FROM paper_trades")
        connection.execute("DELETE FROM paper_pending_orders")
        connection.execute("DELETE FROM paper_equity_history")
        connection.execute(
            """
            UPDATE paper_account
            SET initial_cash = ?, cash = ?, realized_pnl = 0.0, updated_at = ?
            WHERE id = 1
            """,
            (initial_cash, initial_cash, now),
        )
        connection.execute(
            """
            INSERT OR REPLACE INTO paper_equity_history
            (date, total_equity, cash, market_value_krw, total_pnl, total_return_pct, updated_at)
            VALUES (?, ?, ?, 0.0, 0.0, 0.0, ?)
            """,
            (now[:10], initial_cash, initial_cash, now),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise


def execute_order(
    connection,
    *,
    symbol: str,
    name: str,
    side: str,
    quantity: float,
    price: float,
    currency: str = "KRW",
    usd_krw: float = DEFAULT_USD_KRW,
    fx_rates: dict = None,
    memo: str = "",
    ai_score: float = None,
    ai_signal: str = None,
    order_type: str = "market",
):
    """시장가 매수(buy) 또는 매도(sell) 주문을 원자적 트랜잭션으로 체결합니다."""
    init_paper_tables(connection)
    side = (side or "").strip().lower()
    if side not in ("buy", "sell"):
        raise ValueError("주문 구분은 buy 또는 sell이어야 합니다.")
    symbol = (symbol or "").strip().upper()
    name = (name or symbol).strip()
    if not symbol:
        raise ValueError("종목 코드가 필요합니다.")
    memo = str(memo or "").strip()[:200]
    order_type = str(order_type or "market").strip().lower()
    if order_type not in ("market", "limit_buy", "take_profit", "stop_loss"):
        order_type = "market"
    clean_ai_score = None
    if ai_score is not None:
        try:
            v = float(ai_score)
            if math.isfinite(v):
                clean_ai_score = round(v, 3)
        except (TypeError, ValueError):
            clean_ai_score = None
    clean_ai_signal = str(ai_signal or "").strip()[:30] or (
        ("매수" if clean_ai_score > 0.1 else "매도" if clean_ai_score < -0.1 else "중립")
        if clean_ai_score is not None else None
    )

    try:
        qty = float(quantity)
        unit_price = float(price)
    except (TypeError, ValueError):
        raise ValueError("수량과 가격은 숫자여야 합니다.")

    if not math.isfinite(qty) or qty <= 0:
        raise ValueError("주문 수량은 0보다 커야 합니다.")
    if not math.isfinite(unit_price) or unit_price <= 0:
        raise ValueError("유효한 체결 가격이 필요합니다.")

    rate_source = fx_rates if fx_rates is not None else usd_krw
    fx = _fx_multiplier(currency, rate_source)
    unit_krw = unit_price * fx
    gross_krw = qty * unit_krw
    fee_krw = gross_krw * FEE_RATE
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if not connection.in_transaction:
        connection.execute("BEGIN IMMEDIATE")
    try:
        account = dict(
            connection.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
        )
        pos_row = connection.execute(
            "SELECT * FROM paper_positions WHERE symbol = ?", (symbol,)
        ).fetchone()
        pos = dict(pos_row) if pos_row else None

        realized_delta = None
        if side == "buy":
            total_cost = gross_krw + fee_krw
            if total_cost > account["cash"] + 1e-6:
                raise ValueError(
                    f"가상 현금이 부족합니다. (필요: {total_cost:,.0f}원 / 보유: {account['cash']:,.0f}원)"
                )
            new_cash = max(0.0, account["cash"] - total_cost)
            if pos:
                new_qty = pos["quantity"] + qty
                new_avg_price = (pos["quantity"] * pos["avg_price"] + qty * unit_price) / new_qty
                new_avg_krw = (pos["quantity"] * pos["avg_cost_krw"] + total_cost) / new_qty
                connection.execute(
                    """
                    UPDATE paper_positions
                    SET name = ?, currency = ?, quantity = ?, avg_price = ?, avg_cost_krw = ?, updated_at = ?
                    WHERE symbol = ?
                    """,
                    (name, currency.upper(), new_qty, new_avg_price, new_avg_krw, now, symbol),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO paper_positions (symbol, name, currency, quantity, avg_price, avg_cost_krw, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (symbol, name, currency.upper(), qty, unit_price, total_cost / qty, now),
                )
            new_realized = account["realized_pnl"]
        else:
            if not pos or pos["quantity"] + 1e-9 < qty:
                held = pos["quantity"] if pos else 0.0
                raise ValueError(f"보유 수량이 부족합니다. (보유: {held:g}주 / 요청: {qty:g}주)")
            net_proceeds = gross_krw - fee_krw
            cost_basis = pos["avg_cost_krw"] * qty
            realized_delta = net_proceeds - cost_basis
            new_cash = account["cash"] + net_proceeds
            new_realized = account["realized_pnl"] + realized_delta
            remaining = pos["quantity"] - qty
            if remaining <= 1e-9:
                connection.execute("DELETE FROM paper_positions WHERE symbol = ?", (symbol,))
            else:
                connection.execute(
                    "UPDATE paper_positions SET quantity = ?, updated_at = ? WHERE symbol = ?",
                    (remaining, now, symbol),
                )

        connection.execute(
            "UPDATE paper_account SET cash = ?, realized_pnl = ?, updated_at = ? WHERE id = 1",
            (new_cash, new_realized, now),
        )
        cursor = connection.execute(
            """
            INSERT INTO paper_trades
            (timestamp, symbol, name, side, quantity, price, currency, fx_rate, amount_krw, fee_krw, realized_pnl, memo, ai_score, ai_signal, order_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                symbol,
                name,
                side,
                qty,
                unit_price,
                currency.upper(),
                fx,
                gross_krw,
                fee_krw,
                realized_delta,
                memo or None,
                clean_ai_score,
                clean_ai_signal,
                order_type,
            ),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return {
        "trade_id": cursor.lastrowid,
        "timestamp": now,
        "symbol": symbol,
        "name": name,
        "side": side,
        "quantity": qty,
        "price": unit_price,
        "currency": currency.upper(),
        "fx_rate": fx,
        "amount_krw": round(gross_krw, 2),
        "fee_krw": round(fee_krw, 2),
        "realized_pnl": round(realized_delta, 2) if realized_delta is not None else None,
        "memo": memo or None,
        "ai_score": clean_ai_score,
        "ai_signal": clean_ai_signal,
        "order_type": order_type,
    }


TRIGGER_SIDE_MAP = {
    "limit_buy": "buy",
    "take_profit": "sell",
    "stop_loss": "sell",
}


def create_pending_order(
    connection,
    *,
    symbol: str,
    name: str,
    trigger_type: str,
    target_price: float,
    quantity: float,
    currency: str = "KRW",
    memo: str = "",
):
    """지정가 매수 / 목표가 익절 / 손절 예약 주문을 등록합니다."""
    init_paper_tables(connection)
    trigger_type = str(trigger_type or "").strip().lower()
    if trigger_type not in TRIGGER_SIDE_MAP:
        raise ValueError("예약 유형은 limit_buy, take_profit, stop_loss 중 하나여야 합니다.")
    side = TRIGGER_SIDE_MAP[trigger_type]
    symbol = (symbol or "").strip().upper()
    name = (name or symbol).strip()[:100]
    if not symbol:
        raise ValueError("종목 코드가 필요합니다.")
    try:
        qty = float(quantity)
        target = float(target_price)
    except (TypeError, ValueError):
        raise ValueError("수량과 목표 가격은 숫자여야 합니다.")
    if not math.isfinite(qty) or qty <= 0:
        raise ValueError("주문 수량은 0보다 커야 합니다.")
    if not math.isfinite(target) or target <= 0:
        raise ValueError("목표 가격은 0보다 커야 합니다.")

    if side == "sell":
        pos = connection.execute(
            "SELECT quantity FROM paper_positions WHERE symbol = ?", (symbol,)
        ).fetchone()
        held = float(pos["quantity"]) if pos else 0.0
        if held + 1e-9 < qty:
            raise ValueError(f"보유 수량이 부족해 예약 매도를 등록할 수 없습니다. (보유: {held:g}주)")

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    clean_memo = str(memo or "").strip()[:200]
    cursor = connection.execute(
        """
        INSERT INTO paper_pending_orders
        (created_at, symbol, name, side, trigger_type, target_price, quantity, currency, memo, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open')
        """,
        (now, symbol, name, side, trigger_type, target, qty, (currency or "KRW").upper(), clean_memo or None),
    )
    connection.commit()
    return dict(
        connection.execute("SELECT * FROM paper_pending_orders WHERE id = ?", (cursor.lastrowid,)).fetchone()
    )


def cancel_pending_order(connection, order_id: int) -> bool:
    """대기 중인 예약 주문을 취소합니다."""
    init_paper_tables(connection)
    cur = connection.execute(
        "UPDATE paper_pending_orders SET status = 'cancelled' WHERE id = ? AND status = 'open'",
        (int(order_id),),
    )
    connection.commit()
    return cur.rowcount > 0


def evaluate_pending_orders(connection, live_prices: dict, fx_rates: dict = None, ai_score_map: dict = None):
    """실시간 시세와 대기 중인 예약 주문을 대조해 조건 도달 시 원자적으로 체결합니다."""
    init_paper_tables(connection)
    if not live_prices:
        return []
    open_orders = [
        dict(row)
        for row in connection.execute(
            "SELECT * FROM paper_pending_orders WHERE status = 'open' ORDER BY id ASC"
        ).fetchall()
    ]
    if not open_orders:
        return []

    filled_trades = []
    ai_score_map = ai_score_map or {}
    for order in open_orders:
        sym = order["symbol"]
        price = live_prices.get(sym)
        if price is None or not math.isfinite(float(price)) or float(price) <= 0:
            continue
        price = float(price)
        ttype = order["trigger_type"]
        target = float(order["target_price"])
        triggered = (
            (ttype == "limit_buy" and price <= target)
            or (ttype == "take_profit" and price >= target)
            or (ttype == "stop_loss" and price <= target)
        )
        if not triggered:
            continue

        # 중복 체결 방지: 아직 open 상태인지 재확인하고 즉시 체결 처리합니다.
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ai_score = ai_score_map.get(order["name"])
        try:
            trade = execute_order(
                connection,
                symbol=sym,
                name=order["name"],
                side=order["side"],
                quantity=order["quantity"],
                price=price,
                currency=order["currency"],
                fx_rates=fx_rates,
                memo=order.get("memo") or f"{ttype} 자동 체결",
                ai_score=ai_score,
                order_type=ttype,
            )
            connection.execute(
                """
                UPDATE paper_pending_orders
                SET status = 'filled', filled_at = ?, filled_price = ?, trade_id = ?
                WHERE id = ? AND status = 'open'
                """,
                (now, price, trade["trade_id"], order["id"]),
            )
            connection.commit()
            filled_trades.append(trade)
        except ValueError as exc:
            connection.execute(
                """
                UPDATE paper_pending_orders
                SET status = 'failed', filled_at = ?, memo = ?
                WHERE id = ? AND status = 'open'
                """,
                (now, f"체결 실패: {str(exc)[:160]}", order["id"]),
            )
            connection.commit()
    return filled_trades


def _compute_trade_stats(trades: list) -> dict:
    """매매 이력에서 승률·총수수료·AI 시그널 일치 매매 복기 통계를 집계합니다."""
    closed = [t for t in trades if t.get("side") == "sell" and t.get("realized_pnl") is not None]
    wins = [t for t in closed if float(t["realized_pnl"]) > 0]
    total_fees = sum(float(t.get("fee_krw") or 0.0) for t in trades)

    ai_aligned = 0
    ai_contrary = 0
    ai_aligned_pnl = []
    ai_contrary_pnl = []
    for t in trades:
        sc = t.get("ai_score")
        if sc is None:
            continue
        sc = float(sc)
        side = t.get("side")
        if (side == "buy" and sc > 0.1) or (side == "sell" and sc < -0.1):
            ai_aligned += 1
            if t.get("realized_pnl") is not None:
                ai_aligned_pnl.append(float(t["realized_pnl"]))
        elif (side == "buy" and sc < -0.1) or (side == "sell" and sc > 0.1):
            ai_contrary += 1
            if t.get("realized_pnl") is not None:
                ai_contrary_pnl.append(float(t["realized_pnl"]))

    return {
        "total_trades": len(trades),
        "closed_trades": len(closed),
        "win_count": len(wins),
        "win_rate_pct": round(len(wins) / len(closed) * 100.0, 1) if closed else None,
        "total_fees_krw": round(total_fees, 0),
        "ai_aligned_count": ai_aligned,
        "ai_contrary_count": ai_contrary,
        "ai_aligned_realized_pnl": round(sum(ai_aligned_pnl), 0) if ai_aligned_pnl else None,
        "ai_contrary_realized_pnl": round(sum(ai_contrary_pnl), 0) if ai_contrary_pnl else None,
    }


def get_portfolio_summary(connection, live_prices=None, usd_krw=DEFAULT_USD_KRW, fx_rates=None):
    """계좌 잔고, 보유 포지션별 실시간 평가손익, 최근 거래 이력을 반환합니다."""
    init_paper_tables(connection)
    live_prices = live_prices or {}
    rate_source = fx_rates if fx_rates is not None else usd_krw
    resolved_fx = dict(DEFAULT_FX_RATES)
    if isinstance(rate_source, dict):
        for k, v in rate_source.items():
            if v is not None and math.isfinite(float(v)) and float(v) > 0:
                resolved_fx[k.upper()] = float(v)
    elif rate_source is not None and math.isfinite(float(rate_source)) and float(rate_source) > 0:
        resolved_fx["USD"] = float(rate_source)

    account = dict(
        connection.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
    )
    position_rows = [
        dict(row)
        for row in connection.execute(
            "SELECT * FROM paper_positions ORDER BY updated_at DESC"
        ).fetchall()
    ]
    trades = [
        dict(row)
        for row in connection.execute(
            "SELECT * FROM paper_trades ORDER BY id DESC LIMIT 50"
        ).fetchall()
    ]

    positions = []
    total_market_value_krw = 0.0
    total_cost_krw = 0.0
    for pos in position_rows:
        symbol = pos["symbol"]
        currency = pos["currency"]
        fx = _fx_multiplier(currency, resolved_fx)
        current_price = live_prices.get(symbol)
        if current_price is None or not math.isfinite(float(current_price)):
            current_price = pos["avg_price"]
        else:
            current_price = float(current_price)

        market_value_krw = current_price * fx * pos["quantity"]
        cost_krw = pos["avg_cost_krw"] * pos["quantity"]
        unrealized_pnl = market_value_krw - cost_krw
        return_pct = (unrealized_pnl / cost_krw * 100.0) if cost_krw > 0 else 0.0

        total_market_value_krw += market_value_krw
        total_cost_krw += cost_krw
        positions.append(
            {
                "symbol": symbol,
                "name": pos["name"],
                "currency": currency,
                "quantity": pos["quantity"],
                "avg_price": round(pos["avg_price"], 4),
                "current_price": round(current_price, 4),
                "fx_rate": round(fx, 4),
                "cost_krw": round(cost_krw, 0),
                "market_value_krw": round(market_value_krw, 0),
                "unrealized_pnl": round(unrealized_pnl, 0),
                "return_pct": round(return_pct, 2),
                "updated_at": pos["updated_at"],
            }
        )

    cash = float(account["cash"])
    initial_cash = float(account["initial_cash"])
    total_equity = cash + total_market_value_krw
    total_pnl = total_equity - initial_cash
    total_return_pct = (total_pnl / initial_cash * 100.0) if initial_cash > 0 else 0.0
    unrealized_total = total_market_value_krw - total_cost_krw

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        connection.execute(
            """
            INSERT INTO paper_equity_history
            (date, total_equity, cash, market_value_krw, total_pnl, total_return_pct, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(date) DO UPDATE SET
              total_equity = excluded.total_equity,
              cash = excluded.cash,
              market_value_krw = excluded.market_value_krw,
              total_pnl = excluded.total_pnl,
              total_return_pct = excluded.total_return_pct,
              updated_at = excluded.updated_at
            """,
            (
                now_str[:10],
                round(total_equity, 0),
                round(cash, 0),
                round(total_market_value_krw, 0),
                round(total_pnl, 0),
                round(total_return_pct, 2),
                now_str,
            ),
        )
        connection.commit()
    except Exception:
        pass

    equity_history = [
        dict(row)
        for row in connection.execute(
            "SELECT date, total_equity, cash, market_value_krw, total_pnl, total_return_pct FROM paper_equity_history ORDER BY date ASC LIMIT 90"
        ).fetchall()
    ]
    pending_orders = [
        dict(row)
        for row in connection.execute(
            "SELECT * FROM paper_pending_orders WHERE status = 'open' ORDER BY id DESC LIMIT 50"
        ).fetchall()
    ]
    all_trades_for_stats = [
        dict(row)
        for row in connection.execute(
            "SELECT side, fee_krw, realized_pnl, ai_score FROM paper_trades"
        ).fetchall()
    ]

    return {
        "initial_cash": round(initial_cash, 0),
        "cash": round(cash, 0),
        "market_value_krw": round(total_market_value_krw, 0),
        "total_equity": round(total_equity, 0),
        "realized_pnl": round(float(account["realized_pnl"]), 0),
        "unrealized_pnl": round(unrealized_total, 0),
        "total_pnl": round(total_pnl, 0),
        "total_return_pct": round(total_return_pct, 2),
        "usd_krw": round(resolved_fx["USD"], 2),
        "fx_rates": {k: round(v, 4) for k, v in resolved_fx.items()},
        "fee_rate_pct": round(FEE_RATE * 100, 2),
        "positions": positions,
        "trades": trades,
        "pending_orders": pending_orders,
        "equity_history": equity_history,
        "trade_stats": _compute_trade_stats(all_trades_for_stats),
        "updated_at": account["updated_at"],
    }
