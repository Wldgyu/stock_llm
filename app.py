# -*- coding: utf-8 -*-
"""Stock AI 통합 웹 대시보드.

SQLite의 ML/LLM 분석 결과와 yfinance 실시간 시세를 하나의 Flask 서버에서
제공한다. 실행: ``python app.py`` / 접속: http://localhost:5000
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd
import requests as http_requests
import yfinance as yf
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory

from database import DB_PATH, connect_db, table_exists
import paper_trading
from trading_dates import market_session_status


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))
PORT = int(os.environ.get("PORT", "5000"))
POLL_INTERVAL = float(os.environ.get("PRICE_POLL_INTERVAL", "15"))

WATCHLIST = {
    "삼성전자": {"symbol": "005930.KS", "currency": "KRW", "exchange": "KRX"},
    "엔비디아": {"symbol": "NVDA", "currency": "USD", "exchange": "NASDAQ"},
    "인텔": {"symbol": "INTC", "currency": "USD", "exchange": "NASDAQ"},
    "애플": {"symbol": "AAPL", "currency": "USD", "exchange": "NASDAQ"},
    "테슬라": {"symbol": "TSLA", "currency": "USD", "exchange": "NASDAQ"},
    "마이크로소프트": {"symbol": "MSFT", "currency": "USD", "exchange": "NASDAQ"},
}
SYMBOL_TO_NAME = {meta["symbol"]: name for name, meta in WATCHLIST.items()}

# Flask의 자동 정적 라우트를 끄고 공개할 파일만 아래에서 명시합니다.
app = Flask(__name__, static_folder=None)

_price_cache = {}
_candle_cache = {}
_sparkline_cache = {}  # {symbol: {"values": list[float], "fetched_at": float}}
_dynamic_watchlist = {}
_market_overview_cache = {"items": [], "fetched_at": 0.0, "updated_at": ""}
_fundamentals_cache = {}  # {symbol: {"data": dict, "fetched_at": float}}
_cache_lock = threading.Lock()
_paper_order_lock = threading.Lock()
_poll_thread = None
_scheduler_thread = None
_analysis_worker_thread = None
_analysis_job_lock = threading.Lock()
ANALYSIS_STEPS = [
    "주가·거시 데이터",
    "뉴스·펀더멘털",
    "LSTM·XAI",
    "TabPFN·XAI",
    "주식전문가",
    "뉴스전문가",
    "최종결정자",
]
_analysis_job = {
    "status": "idle", "name": None, "symbol": None, "mode": None, "scope": "official", "message": "",
    "step_index": 0, "total_steps": len(ANALYSIS_STEPS), "step_label": "", "steps": ANALYSIS_STEPS,
}
_analysis_queue = []  # [{"name", "symbol", "mode", "scope"}]
_analysis_recent = []  # 최근 완료 5건 기록
_fx_cache = {}  # {currency: {"rate": float, "fetched_at": float}}
SYMBOL_PATTERN = re.compile(r"^[A-Z0-9.^=-]{1,24}$")
STEP_MARKER_PATTERN = re.compile(r"\[STEP\s+(\d+)/(\d+)\]\s*(.+)")

MARKET_OVERVIEW_SYMBOLS = [
    ("KOSPI", "KOSPI", "^KS11", "pt"),
    ("NASDAQ", "NASDAQ", "^IXIC", "pt"),
    ("SP500", "S&P 500", "^GSPC", "pt"),
    ("SOX", "SOX", "^SOX", "pt"),
    ("USDKRW", "USD/KRW", "KRW=X", "원"),
    ("VIX", "VIX", "^VIX", ""),
]


# ---------------------------------------------------------------------------
# 공통 변환 및 실시간 데이터
# ---------------------------------------------------------------------------
def _to_float(value):
    if value is None:
        return None
    try:
        number = float(value)
        return number if pd.notna(number) else None
    except (TypeError, ValueError):
        return None


def _currency_for_symbol(symbol):
    """검색 결과의 거래소 접미사로 표시 통화를 추정합니다."""
    suffix_map = {
        ".KS": "KRW",
        ".KQ": "KRW",
        ".T": "JPY",
        ".HK": "HKD",
        ".L": "GBP",
        ".TO": "CAD",
    }
    return next(
        (currency for suffix, currency in suffix_map.items() if symbol.endswith(suffix)),
        "USD",
    )


def _register_dynamic_stock(name, symbol, currency, exchange):
    """선택한 검색 종목을 일정 시간 실시간 갱신 대상에 추가합니다."""
    with _cache_lock:
        _dynamic_watchlist[symbol] = {
            "name": name,
            "symbol": symbol,
            "currency": currency,
            "exchange": exchange,
            "last_used": time.time(),
        }


def _quote_for(name, meta):
    """1분봉을 우선 사용해 정규장·장전·장후 최신 가격을 조회한다."""
    symbol = meta["symbol"]
    ticker = yf.Ticker(symbol)
    fast_info = ticker.fast_info
    previous = _to_float(getattr(fast_info, "previous_close", None))
    average_volume = _to_float(
        getattr(fast_info, "three_month_average_volume", None)
    )
    price = None
    volume = None
    price_timestamp = datetime.now()

    try:
        # fast_info.last_price는 장전·장후에 종가로 고정될 수 있어 1분봉을 우선합니다.
        intraday = ticker.history(
            period="1d",
            interval="1m",
            prepost=True,
            auto_adjust=True,
        )
        if not intraday.empty:
            price = _to_float(intraday["Close"].dropna().iloc[-1])
            volume = _to_float(intraday["Volume"].fillna(0).sum())
            price_timestamp = intraday.index[-1]
    except Exception as exc:
        print(f"[실시간 시세] {symbol} 1분봉 조회 실패: {exc}")

    if price is None:
        price = _to_float(getattr(fast_info, "last_price", None))
        volume = average_volume

    if price is None:
        history = ticker.history(period="2d", interval="1d", auto_adjust=True)
        if not history.empty:
            price = _to_float(history["Close"].iloc[-1])
            previous = _to_float(history["Close"].iloc[-2]) if len(history) > 1 else price

    if price is None:
        return None

    previous = previous or price
    change = price - previous
    percent = (change / previous * 100) if previous else 0.0
    return {
        "name": name,
        "symbol": symbol,
        "price": round(price, 4),
        "change": round(change, 4),
        "pct": round(percent, 4),
        "volume": int(volume) if volume else 0,
        "ts": price_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "currency": meta["currency"],
        "exchange": meta["exchange"],
    }


def _refresh_sparklines(symbols):
    """관심종목의 최근 14거래일 종가 스파크라인을 배치로 가볍게 갱신합니다(10분 TTL)."""
    now = time.time()
    with _cache_lock:
        stale = [
            sym for sym in symbols
            if sym not in _sparkline_cache or (now - _sparkline_cache[sym]["fetched_at"] > 600)
        ]
    if not stale:
        return
    try:
        raw = yf.download(
            stale if len(stale) > 1 else stale[0],
            period="1mo",
            interval="1d",
            auto_adjust=True,
            progress=False,
            group_by="ticker" if len(stale) > 1 else "column",
        )
        if raw is None or raw.empty:
            return
        updated = {}
        if len(stale) == 1:
            closes = raw["Close"] if "Close" in raw.columns else raw.iloc[:, 0]
            if isinstance(closes, pd.DataFrame):
                closes = closes.iloc[:, 0]
            vals = [round(float(v), 4) for v in closes.dropna().tail(14).tolist() if pd.notna(v)]
            if len(vals) >= 2:
                updated[stale[0]] = {"values": vals, "fetched_at": now}
        else:
            for sym in stale:
                try:
                    sub = raw[sym] if sym in raw.columns.get_level_values(0) else None
                    if sub is None or sub.empty or "Close" not in sub.columns:
                        continue
                    vals = [round(float(v), 4) for v in sub["Close"].dropna().tail(14).tolist() if pd.notna(v)]
                    if len(vals) >= 2:
                        updated[sym] = {"values": vals, "fetched_at": now}
                except Exception:
                    continue
        if updated:
            with _cache_lock:
                _sparkline_cache.update(updated)
    except Exception as exc:
        print(f"[스파크라인] 배치 갱신 생략: {exc}")


def _evaluate_pending_paper_orders():
    """대기 중인 모의투자 예약 주문이 있으면 최신 시세로 조건 체결을 점검합니다."""
    with _cache_lock:
        live_prices = {s: q["price"] for s, q in _price_cache.items() if q.get("price") is not None}
    if not live_prices:
        return
    with _paper_order_lock:
        conn = get_connection()
        try:
            if not table_exists(conn, "paper_pending_orders"):
                return
            open_rows = conn.execute(
                "SELECT DISTINCT currency FROM paper_pending_orders WHERE status = 'open'"
            ).fetchall()
            if not open_rows:
                return
            currencies = {r["currency"] for r in open_rows} | {"USD"}
            fx_rates = _get_fx_rates_for(currencies)
            personas = _latest_persona_map(conn)
            ai_scores = {name: p.get("score") for name, p in personas.items() if p.get("score") is not None}
            filled = paper_trading.evaluate_pending_orders(conn, live_prices, fx_rates=fx_rates, ai_score_map=ai_scores)
            for t in filled:
                print(f"[모의투자 예약 체결] {t['name']}({t['symbol']}) {t['order_type']} {t['quantity']}주 @ {t['price']}")
        except Exception as exc:
            print(f"[모의투자 예약 점검] 오류: {exc}")
        finally:
            conn.close()


def _poll_prices():
    while True:
        now = time.time()
        with _cache_lock:
            expired = [
                symbol
                for symbol, item in _dynamic_watchlist.items()
                if now - item["last_used"] > 1800
            ]
            for symbol in expired:
                _dynamic_watchlist.pop(symbol, None)
                _price_cache.pop(symbol, None)
            dynamic_items = [
                (item["name"], item.copy())
                for item in _dynamic_watchlist.values()
            ]

        # 사용자 커스텀 관심종목 + 보유·예약 중인 모의투자 종목도 실시간 폴링 대상에 포함합니다.
        watchlist_items = list(WATCHLIST.items())
        try:
            conn_poll = get_connection()
            try:
                user_wl = _load_watchlist(conn_poll)
                if user_wl:
                    watchlist_items = list(user_wl.items())
                if table_exists(conn_poll, "paper_positions"):
                    for row in conn_poll.execute(
                        "SELECT symbol, name, currency FROM paper_positions"
                    ).fetchall():
                        dynamic_items.append(
                            (
                                row["name"],
                                {
                                    "name": row["name"],
                                    "symbol": row["symbol"],
                                    "currency": row["currency"],
                                    "exchange": "",
                                },
                            )
                        )
                if table_exists(conn_poll, "paper_pending_orders"):
                    for row in conn_poll.execute(
                        "SELECT symbol, name, currency FROM paper_pending_orders WHERE status = 'open'"
                    ).fetchall():
                        dynamic_items.append(
                            (
                                row["name"],
                                {
                                    "name": row["name"],
                                    "symbol": row["symbol"],
                                    "currency": row["currency"],
                                    "exchange": "",
                                },
                            )
                        )
            finally:
                conn_poll.close()
        except Exception as exc:
            print(f"[실시간 시세] 관심/보유 종목 조회 실패: {exc}")

        deduped = []
        seen_symbols = set()
        for name, meta in watchlist_items + dynamic_items:
            sym = meta["symbol"]
            if sym in seen_symbols:
                continue
            seen_symbols.add(sym)
            deduped.append((name, meta))

        if deduped:
            max_workers = min(6, len(deduped))
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="quote-fetch") as pool:
                future_map = {
                    pool.submit(_quote_for, name, meta): meta["symbol"]
                    for name, meta in deduped
                }
                for fut in as_completed(future_map):
                    sym = future_map[fut]
                    try:
                        quote = fut.result()
                        if quote:
                            with _cache_lock:
                                _price_cache[sym] = quote
                    except Exception as exc:
                        print(f"[실시간 시세] {sym} 조회 실패: {exc}")

            wl_symbols = [meta["symbol"] for _, meta in watchlist_items]
            if wl_symbols:
                _refresh_sparklines(wl_symbols)
            _evaluate_pending_paper_orders()

        time.sleep(POLL_INTERVAL)


def start_price_poller():
    """개발 재로더에서도 폴링 스레드가 중복 생성되지 않도록 보호한다."""
    global _poll_thread
    if _poll_thread and _poll_thread.is_alive():
        return
    _poll_thread = threading.Thread(target=_poll_prices, name="stock-price-poller", daemon=True)
    _poll_thread.start()
    start_analysis_scheduler()


@app.before_request
def ensure_price_poller():
    """python app.py와 flask run 모두에서 시세 수집기를 한 번 시작합니다."""
    start_price_poller()


def _calculate_indicators(frame):
    frame = frame.copy()
    close = frame["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    frame["MA5"] = close.rolling(5).mean()
    frame["MA20"] = close.rolling(20).mean()
    frame["MA60"] = close.rolling(60).mean()
    rolling_std = close.rolling(20).std()
    frame["BB_UP"] = frame["MA20"] + (2 * rolling_std)
    frame["BB_LOW"] = frame["MA20"] - (2 * rolling_std)

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    relative_strength = gain / (loss + 1e-9)
    frame["RSI"] = 100 - (100 / (1 + relative_strength))
    fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
    slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
    frame["MACD"] = fast - slow
    frame["MACD_SIGNAL"] = frame["MACD"].ewm(span=9, adjust=False, min_periods=9).mean()
    frame["MACD_OSC"] = frame["MACD"] - frame["MACD_SIGNAL"]
    return frame


def _frame_to_candles(frame):
    candles = []
    for timestamp, row in frame.iterrows():
        if isinstance(timestamp, pd.Timestamp):
            has_time = bool(timestamp.hour or timestamp.minute)
            label = timestamp.strftime("%Y-%m-%d %H:%M" if has_time else "%Y-%m-%d")
        else:
            label = str(timestamp)

        candles.append(
            {
                "t": label,
                "o": _to_float(row.get("Open")),
                "h": _to_float(row.get("High")),
                "l": _to_float(row.get("Low")),
                "c": _to_float(row.get("Close")),
                "v": _to_float(row.get("Volume")),
                "ma5": _to_float(row.get("MA5")),
                "ma20": _to_float(row.get("MA20")),
                "ma60": _to_float(row.get("MA60")),
                "bb_up": _to_float(row.get("BB_UP")),
                "bb_low": _to_float(row.get("BB_LOW")),
                "rsi": _to_float(row.get("RSI")),
                "macd": _to_float(row.get("MACD")),
                "macd_signal": _to_float(row.get("MACD_SIGNAL")),
                "macd_osc": _to_float(row.get("MACD_OSC")),
            }
        )
    return candles


INTERVAL_MAP = {
    "1m": ("1d", "1m"),
    "5m": ("5d", "5m"),
    "15m": ("5d", "15m"),
    "1h": ("1mo", "1h"),
    "1d": ("1y", "1d"),
    "1wk": ("5y", "1wk"),
}


# ---------------------------------------------------------------------------
# SQLite 조회
# ---------------------------------------------------------------------------
def get_connection():
    return connect_db(row_factory=True)


def _init_watchlist_table(connection):
    """사용자 커스텀 관심종목 테이블을 초기화하고 최초 1회 기본 종목을 등록합니다."""
    existed = table_exists(connection, "user_watchlist")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS user_watchlist (
            symbol   TEXT PRIMARY KEY,
            name     TEXT NOT NULL,
            currency TEXT NOT NULL DEFAULT 'USD',
            exchange TEXT NOT NULL DEFAULT '',
            added_at TEXT NOT NULL
        )
        """
    )
    if not existed:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for idx, (name, meta) in enumerate(WATCHLIST.items()):
            connection.execute(
                """
                INSERT OR IGNORE INTO user_watchlist (symbol, name, currency, exchange, added_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (meta["symbol"], name, meta["currency"], meta.get("exchange", ""), f"{now}.{idx:02d}"),
            )
    connection.commit()


def _load_watchlist(connection):
    """DB의 사용자 커스텀 관심종목 사전을 반환합니다."""
    _init_watchlist_table(connection)
    rows = connection.execute(
        "SELECT symbol, name, currency, exchange FROM user_watchlist ORDER BY added_at ASC"
    ).fetchall()
    return {
        row["name"]: {
            "symbol": row["symbol"],
            "currency": row["currency"],
            "exchange": row["exchange"] or "",
        }
        for row in rows
    }


def _init_schedule_table(connection):
    """정기 자동 분석 스케줄 설정 테이블을 초기화합니다."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis_schedule (
            id            INTEGER PRIMARY KEY CHECK (id = 1),
            enabled       INTEGER NOT NULL DEFAULT 0,
            run_time      TEXT NOT NULL DEFAULT '16:10',
            mode          TEXT NOT NULL DEFAULT 'simple',
            last_run_date TEXT,
            last_status   TEXT,
            updated_at    TEXT NOT NULL
        )
        """
    )
    row = connection.execute("SELECT id FROM analysis_schedule WHERE id = 1").fetchone()
    if not row:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        connection.execute(
            """
            INSERT INTO analysis_schedule (id, enabled, run_time, mode, last_run_date, last_status, updated_at)
            VALUES (1, 0, '16:10', 'simple', NULL, '대기', ?)
            """,
            (now,),
        )
    connection.commit()


def _get_schedule_state(connection):
    _init_schedule_table(connection)
    row = dict(connection.execute("SELECT * FROM analysis_schedule WHERE id = 1").fetchone())
    return {
        "enabled": bool(row.get("enabled")),
        "run_time": row.get("run_time") or "16:10",
        "mode": row.get("mode") or "simple",
        "last_run_date": row.get("last_run_date"),
        "last_status": row.get("last_status") or "대기",
        "updated_at": row.get("updated_at") or "",
    }


def _scheduler_loop():
    """평일 지정 시각이 되면 관심종목 일괄 분석을 1일 1회 자동 실행합니다."""
    while True:
        try:
            now = datetime.now()
            if now.weekday() < 5:  # 월~금
                today_str = now.strftime("%Y-%m-%d")
                hhmm = now.strftime("%H:%M")
                conn = get_connection()
                try:
                    sched = _get_schedule_state(conn)
                    should_run = (
                        sched["enabled"]
                        and sched["last_run_date"] != today_str
                        and hhmm >= sched["run_time"]
                    )
                    wl = _load_watchlist(conn) if should_run else {}
                finally:
                    conn.close()
                if should_run and wl:
                    mode = sched["mode"] if sched["mode"] in ("simple", "professional") else "simple"
                    items = [
                        {
                            "name": stock_name,
                            "symbol": meta["symbol"],
                            "mode": mode,
                            "scope": market_session_status(meta["symbol"])["recommended_scope"],
                        }
                        for stock_name, meta in wl.items()
                    ]
                    enqueued, _ = _enqueue_analysis_items(items)
                    conn = get_connection()
                    try:
                        _init_schedule_table(conn)
                        conn.execute(
                            """
                            UPDATE analysis_schedule
                            SET last_run_date = ?, last_status = ?, updated_at = ?
                            WHERE id = 1
                            """,
                            (
                                today_str,
                                f"예약 등록 ({enqueued}종목)",
                                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            ),
                        )
                        conn.commit()
                    finally:
                        conn.close()
        except Exception as exc:
            print(f"[예약 분석 스케줄러] 오류: {exc}")
        time.sleep(30)


def start_analysis_scheduler():
    """예약 분석 백그라운드 스레드를 한 번만 시작합니다."""
    global _scheduler_thread
    if _scheduler_thread and _scheduler_thread.is_alive():
        return
    _scheduler_thread = threading.Thread(
        target=_scheduler_loop, name="stock-analysis-scheduler", daemon=True
    )
    _scheduler_thread.start()


def _latest_analysis_map(connection):
    if not table_exists(connection, "analysis_log"):
        return {}
    rows = connection.execute(
        """
        SELECT a.*
        FROM analysis_log a
        INNER JOIN (
            SELECT name, MAX(id) AS latest_id
            FROM analysis_log
            GROUP BY name
        ) latest ON latest.latest_id = a.id
        """
    ).fetchall()
    return {row["name"]: dict(row) for row in rows}


def _latest_persona_map(connection):
    if not table_exists(connection, "persona_discussion_log"):
        return {}
    if not table_exists(connection, "analysis_log"):
        return {}
    columns = {row[1] for row in connection.execute("PRAGMA table_info(persona_discussion_log)")}
    if "analysis_id" not in columns:
        return {}  # 기존 기록은 ML과의 연결을 추측하지 않습니다.
    status_column = "p.analysis_status" if "analysis_status" in columns else "NULL"
    role_count = ("(SELECT COUNT(DISTINCT q.persona) FROM persona_discussion_log q "
                  "WHERE q.analysis_id=p.analysis_id AND q.run_id=p.run_id "
                  "AND q.persona IN ('주식전문가', '뉴스기업전문가', '최종결정자') AND q.score IS NOT NULL)"
                  if "run_id" in columns else "NULL")
    rows = connection.execute(
        f"""
        SELECT p.ticker_name, p.score, p.opinion, p.timestamp, {status_column} AS analysis_status,
               {role_count} AS successful_roles
        FROM persona_discussion_log p
        JOIN (SELECT name, MAX(id) AS id FROM analysis_log GROUP BY name) a
          ON p.analysis_id=a.id AND p.ticker_name=a.name
        WHERE p.persona='최종결정자'
          AND p.id=(SELECT MAX(q.id) FROM persona_discussion_log q
                    WHERE q.analysis_id=a.id AND q.ticker_name=a.name
                      AND q.persona='최종결정자')
        """
    ).fetchall()
    return {
        row["ticker_name"]: {
            "score": row["score"],
            "opinion": row["opinion"] or "",
            "timestamp": row["timestamp"],
            "analysis_status": row["analysis_status"] or ("failed" if row["score"] is None else
                "partial" if row["successful_roles"] is not None and row["successful_roles"] < 3 else "complete"),
        }
        for row in rows
    }


def _trend(value, mode="rsi"):
    if value is None:
        return "⚪", "분석 없음"
    value = float(value or 0)
    if mode == "rsi":
        if value > 70:
            return "🔴", "과매수"
        if value < 30:
            return "🟢", "과매도(반등)"
    else:
        if value > 0.1:
            return "🟢", "매수 우세"
        if value < -0.1:
            return "🔴", "매도 우세"
    return "⚖️", "중립"


def _model_validation_payload(analysis):
    """DB의 모델 검증 JSON을 API에서 사용할 구조로 변환합니다."""
    models = {}
    for model_name, column in (
        ("lstm", "lstm_metrics_json"),
        ("tabpfn", "tabpfn_metrics_json"),
    ):
        raw_metrics = analysis.get(column)
        if not raw_metrics:
            continue
        try:
            metrics = (
                raw_metrics
                if isinstance(raw_metrics, dict)
                else json.loads(raw_metrics)
            )
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(metrics, dict):
            models[model_name] = metrics

    lstm_m = models.get("lstm")
    if isinstance(lstm_m, dict) and isinstance(lstm_m.get("ensemble_metrics"), dict):
        models["ensemble"] = lstm_m["ensemble_metrics"]

    warnings = [
        metrics["baseline_warning"]
        for key, metrics in models.items()
        if key != "ensemble" and metrics.get("baseline_warning")
    ]
    return {
        "models": models,
        "warnings": warnings,
        "has_warning": bool(warnings),
    }


def _parse_json_field(raw_value):
    if not raw_value:
        return None
    if isinstance(raw_value, (dict, list)):
        return raw_value
    try:
        return json.loads(raw_value)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def _stock_payload(name, analysis=None, persona=None, watchlist_map=None, include_validation=True):
    analysis = analysis or {}
    persona = persona or {}
    wl = watchlist_map if watchlist_map is not None else WATCHLIST
    watch = wl.get(name, {})
    symbol = analysis.get("symbol") or watch.get("symbol", "")
    in_watchlist = name in wl or any(m.get("symbol") == symbol for m in wl.values())

    with _cache_lock:
        quote = dict(_price_cache.get(symbol, {}))
        spark = list((_sparkline_cache.get(symbol) or {}).get("values") or [])

    rsi = _to_float(analysis.get("rsi"))
    if rsi is not None:
        trend_emoji, trend_label = _trend(rsi, "rsi")
    elif persona and persona.get("score") is None:
        trend_emoji, trend_label = "❌", "AI 분석 실패"
    else:
        trend_emoji, trend_label = _trend(persona.get("score"), "score")
    source_parts = []
    if analysis:
        source_parts.append("ml")
    if persona:
        source_parts.append("llm")
    if watch:
        source_parts.append("live")

    return {
        "name": name,
        "symbol": symbol,
        "in_watchlist": in_watchlist,
        "currency": quote.get("currency") or watch.get("currency") or _currency_for_symbol(symbol),
        "exchange": quote.get("exchange") or watch.get("exchange", ""),
        "price": quote.get("price"),
        "change": quote.get("change"),
        "pct": quote.get("pct"),
        "volume": quote.get("volume"),
        "live_timestamp": quote.get("ts", ""),
        "timestamp": analysis.get("timestamp") or persona.get("timestamp", ""),
        "last_close": analysis.get("last_close"),
        "rsi": rsi,
        "trend_emoji": trend_emoji,
        "trend_label": trend_label,
        "support": analysis.get("support"),
        "resistance": analysis.get("resistance"),
        "usd_krw": analysis.get("usd_krw"),
        "sox": analysis.get("sox"),
        "pred_low": analysis.get("pred_low"),
        "pred_high": analysis.get("pred_high"),
        "lstm_t1": analysis.get("lstm_t1"),
        "lstm_t4": analysis.get("lstm_t4"),
        "lstm_t7": analysis.get("lstm_t7"),
        "tabpfn_t1": analysis.get("tabpfn_t1"),
        "tabpfn_t4": analysis.get("tabpfn_t4"),
        "tabpfn_t7": analysis.get("tabpfn_t7"),
        "ensemble_t1": analysis.get("ensemble_t1"),
        "ensemble_t4": analysis.get("ensemble_t4"),
        "ensemble_t7": analysis.get("ensemble_t7"),
        "analysis_scope": analysis.get("analysis_scope") or "official",
        "intraday_snapshot": _parse_json_field(analysis.get("intraday_snapshot_json")),
        "sector_benchmark": _parse_json_field(analysis.get("sector_benchmark_json")),
        "sparkline": spark,
        "model_validation": _model_validation_payload(analysis) if include_validation else None,
        "fundamentals": _parse_json_field(analysis.get("fundamentals_json")) if include_validation else None,
        "risk_score": analysis.get("risk_score"),
        "analysis_id": analysis.get("id"),
        "llm_status": (persona.get("analysis_status") or ("failed" if persona.get("score") is None else "complete")) if persona else "unavailable",
        "final_score": persona.get("score"),
        "final_opinion": persona.get("opinion", "")[:200],
        "source": "+".join(source_parts) or "none",
    }


# ---------------------------------------------------------------------------
# 정적 페이지 및 통합 API
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/app.js")
def frontend_script():
    return send_from_directory(BASE_DIR, "app.js")


@app.route("/t1_report.js")
def frontend_oos_report_script():
    return send_from_directory(BASE_DIR, "t1_report.js")


@app.route("/style.css")
def frontend_style():
    return send_from_directory(BASE_DIR, "style.css")


@app.route("/api/search")
def api_search():
    """한국어 종목명, 영문명 또는 티커로 실제 거래 종목을 검색합니다."""
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"query": query, "results": []})
    if len(query) > 80:
        return jsonify({"error": "검색어는 80자 이내로 입력하세요."}), 400

    results = []
    seen_symbols = set()

    # ── DB에서 분석 이력이 있는 동적 종목과 커스텀 관심종목도 함께 확인합니다.
    analyzed_names = set()
    user_wl = dict(WATCHLIST)
    conn_search = get_connection()
    try:
        analyzed_names = set(_latest_analysis_map(conn_search).keys())
        user_wl = _load_watchlist(conn_search)
    finally:
        conn_search.close()
    wl_by_sym = {meta["symbol"]: name for name, meta in user_wl.items()}

    def add_result(name, symbol, exchange, quote_type="EQUITY"):
        symbol = str(symbol or "").strip().upper()
        if not SYMBOL_PATTERN.fullmatch(symbol) or symbol in seen_symbols:
            return
        tracked_name = wl_by_sym.get(symbol) or SYMBOL_TO_NAME.get(symbol)
        final_name = tracked_name or str(name or symbol)
        results.append(
            {
                "name": final_name,
                "symbol": symbol,
                "exchange": str(exchange or ""),
                "currency": _currency_for_symbol(symbol),
                "quote_type": quote_type,
                "tracked": tracked_name is not None or final_name in analyzed_names,
                "in_watchlist": symbol in wl_by_sym,
                "search_result": True,
            }
        )
        seen_symbols.add(symbol)

    # 기존 관심 종목은 한글 일부 검색도 바로 찾을 수 있게 먼저 확인합니다.
    lowered_query = query.casefold()
    for name, meta in user_wl.items():
        if lowered_query in name.casefold() or lowered_query in meta["symbol"].casefold():
            add_result(name, meta["symbol"], meta["exchange"])

    # 네이버 자동완성은 국내 종목의 한글명과 종목코드를 제공합니다.
    try:
        response = http_requests.get(
            "https://ac.stock.naver.com/ac",
            params={"q": query, "target": "stock"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=8,
        )
        response.raise_for_status()
        for item in response.json().get("items", []):
            market = item.get("typeCode", "")
            suffix = ".KS" if market == "KOSPI" else ".KQ" if market == "KOSDAQ" else ""
            if suffix:
                add_result(
                    item.get("name"),
                    f"{item.get('code', '')}{suffix}",
                    item.get("typeName") or market,
                )
    except Exception as exc:
        app.logger.warning("국내 종목 검색 실패: %s", exc)

    # Yahoo Finance 검색은 미국을 포함한 해외 종목명과 티커를 처리합니다.
    try:
        search = yf.Search(
            query,
            max_results=10,
            news_count=0,
            lists_count=0,
            include_research=False,
            raise_errors=True,
        )
        for item in search.quotes:
            quote_type = str(item.get("quoteType", "")).upper()
            if quote_type not in {"EQUITY", "ETF", "INDEX"}:
                continue
            add_result(
                item.get("longname") or item.get("shortname"),
                item.get("symbol"),
                item.get("exchDisp") or item.get("exchange"),
                quote_type,
            )
    except Exception as exc:
        app.logger.warning("해외 종목 검색 실패: %s", exc)

    return jsonify({"query": query, "results": results[:10]})


@app.route("/api/status")
def api_status():
    connection = get_connection()
    try:
        has_analysis = table_exists(connection, "analysis_log")
        has_persona = table_exists(connection, "persona_discussion_log")
        user_wl = _load_watchlist(connection)
        analysis_count = (
            connection.execute("SELECT COUNT(*) FROM analysis_log").fetchone()[0]
            if has_analysis
            else 0
        )
        persona_count = (
            connection.execute("SELECT COUNT(*) FROM persona_discussion_log").fetchone()[0]
            if has_persona
            else 0
        )
        with _cache_lock:
            live_count = sum(
                meta["symbol"] in _price_cache for meta in user_wl.values()
            )
            search_live_count = len(_dynamic_watchlist)
        return jsonify(
            {
                "has_analysis": has_analysis,
                "has_persona": has_persona,
                "analysis_count": analysis_count,
                "persona_count": persona_count,
                "live_count": live_count,
                "watchlist_count": len(user_wl),
                "search_live_count": search_live_count,
                "default_llm_mode": os.environ.get("LLM_ANALYSIS_MODE", "simple").strip().lower(),
                "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    finally:
        connection.close()


@app.route("/api/watchlist", methods=["GET", "POST"])
def api_watchlist():
    if request.method == "GET":
        connection = get_connection()
        try:
            wl = _load_watchlist(connection)
            return jsonify({
                "items": [{"name": n, **m} for n, m in wl.items()],
                "count": len(wl),
            })
        finally:
            connection.close()

    payload, error_response = _parse_local_json_request("관심종목 변경은 로컬 환경에서만 가능합니다.")
    if error_response:
        return error_response
    symbol = str(payload.get("symbol") or "").strip().upper()
    name = str(payload.get("name") or symbol).strip()[:100]
    currency = str(payload.get("currency") or _currency_for_symbol(symbol)).strip().upper()[:8]
    exchange = str(payload.get("exchange") or "").strip()[:40]
    if not symbol or not SYMBOL_PATTERN.fullmatch(symbol):
        return jsonify({"error": "올바른 종목 코드가 필요합니다."}), 400

    connection = get_connection()
    try:
        _init_watchlist_table(connection)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        connection.execute(
            """
            INSERT INTO user_watchlist (symbol, name, currency, exchange, added_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET name=excluded.name, currency=excluded.currency, exchange=excluded.exchange
            """,
            (symbol, name, currency, exchange, now),
        )
        connection.commit()
        _register_dynamic_stock(name, symbol, currency, exchange)
        wl = _load_watchlist(connection)
        return jsonify({"items": [{"name": n, **m} for n, m in wl.items()], "count": len(wl)}), 201
    finally:
        connection.close()


@app.route("/api/watchlist/<string:symbol>", methods=["DELETE"])
def api_watchlist_delete(symbol):
    if request.remote_addr not in ("127.0.0.1", "::1"):
        return jsonify({"error": "관심종목 삭제는 로컬 환경에서만 가능합니다."}), 403
    symbol = symbol.strip().upper()
    if not SYMBOL_PATTERN.fullmatch(symbol):
        return jsonify({"error": "올바른 종목 코드가 필요합니다."}), 400
    connection = get_connection()
    try:
        _init_watchlist_table(connection)
        connection.execute("DELETE FROM user_watchlist WHERE symbol = ?", (symbol,))
        connection.commit()
        wl = _load_watchlist(connection)
        return jsonify({"items": [{"name": n, **m} for n, m in wl.items()], "count": len(wl)})
    finally:
        connection.close()


@app.route("/api/market-overview")
def api_market_overview():
    """KOSPI·NASDAQ·S&P500·SOX·USD/KRW·VIX 주요 거시지표 요약 시세를 반환합니다(2분 TTL 캐시)."""
    force = request.args.get("refresh") == "1"
    now = time.time()
    with _cache_lock:
        if not force and _market_overview_cache["items"] and (now - _market_overview_cache["fetched_at"] < 120):
            return jsonify({
                "items": _market_overview_cache["items"],
                "updated_at": _market_overview_cache["updated_at"],
                "cached": True,
            })

    def _fetch_one_macro(entry):
        key, label, sym, unit = entry
        price = None
        prev = None
        try:
            tk = yf.Ticker(sym)
            fi = tk.fast_info
            price = _to_float(getattr(fi, "last_price", None))
            prev = _to_float(getattr(fi, "previous_close", None))
            if price is None or prev is None:
                hist = tk.history(period="5d", interval="1d", auto_adjust=True)
                if not hist.empty:
                    closes = hist["Close"].dropna()
                    if len(closes) >= 1:
                        price = _to_float(closes.iloc[-1])
                    if len(closes) >= 2:
                        prev = _to_float(closes.iloc[-2])
        except Exception as exc:
            app.logger.warning("시장 지표(%s) 조회 실패: %s", sym, exc)
        if price is None:
            return None
        prev = prev or price
        change = price - prev
        pct = (change / prev * 100.0) if prev else 0.0
        return {
            "key": key,
            "label": label,
            "symbol": sym,
            "price": round(price, 2),
            "change": round(change, 2),
            "pct": round(pct, 2),
            "unit": unit,
        }

    items = []
    with ThreadPoolExecutor(max_workers=len(MARKET_OVERVIEW_SYMBOLS), thread_name_prefix="macro-fetch") as pool:
        results = list(pool.map(_fetch_one_macro, MARKET_OVERVIEW_SYMBOLS))
    items = [item for item in results if item is not None]

    updated_at = datetime.now().strftime("%H:%M:%S")
    if items:
        with _cache_lock:
            _market_overview_cache["items"] = items
            _market_overview_cache["fetched_at"] = now
            _market_overview_cache["updated_at"] = updated_at
    return jsonify({"items": items, "updated_at": updated_at, "cached": False})


@app.route("/api/stocks")
def api_stocks():
    connection = get_connection()
    try:
        user_wl = _load_watchlist(connection)
        analyses = _latest_analysis_map(connection)
        personas = _latest_persona_map(connection)
        names = list(user_wl)
        names.extend(sorted((set(analyses) | set(personas)) - set(names)))
        stocks = [
            _stock_payload(name, analyses.get(name), personas.get(name), watchlist_map=user_wl, include_validation=False)
            for name in names
        ]
        return jsonify({"stocks": stocks, "watchlist_count": len(user_wl)})
    finally:
        connection.close()


@app.route("/api/stock/<string:name>")
def api_stock_detail(name):
    connection = get_connection()
    try:
        user_wl = _load_watchlist(connection)
        analyses = _latest_analysis_map(connection)
        personas = _latest_persona_map(connection)
        analysis = analyses.get(name)
        persona = personas.get(name)
        if name not in user_wl and name not in WATCHLIST and not analysis and not persona:
            return jsonify({"error": f"종목 '{name}' 데이터가 없습니다."}), 404

        history_count = (
            connection.execute(
                "SELECT COUNT(*) FROM analysis_log WHERE name=?", (name,)
            ).fetchone()[0]
            if analysis
            else 0
        )

        stock = _stock_payload(name, analysis, persona, watchlist_map=user_wl)
        latest = dict(analysis) if analysis else {
            "name": name,
            "symbol": stock["symbol"],
            "last_close": None,
            "rsi": None,
            "support": None,
            "resistance": None,
            "usd_krw": None,
            "sox": None,
            "pred_low": None,
            "pred_high": None,
            "lstm_t1": None,
            "lstm_t4": None,
            "lstm_t7": None,
            "tabpfn_t1": None,
            "tabpfn_t4": None,
            "tabpfn_t7": None,
            "risk_score": None,
        }
        latest.pop("sentiment", None)
        latest.pop("sent_label", None)
        latest.pop("lstm_metrics_json", None)
        latest.pop("tabpfn_metrics_json", None)
        latest.pop("fundamentals_json", None)
        latest.pop("intraday_snapshot_json", None)
        latest.pop("sector_benchmark_json", None)
        latest["model_validation"] = stock["model_validation"]
        latest["fundamentals"] = stock["fundamentals"]
        latest["analysis_scope"] = stock["analysis_scope"]
        latest["intraday_snapshot"] = stock["intraday_snapshot"]
        latest["sector_benchmark"] = stock["sector_benchmark"]
        stock.update(
            {
                "latest": latest,
                "market_session": market_session_status(stock["symbol"]) if stock["symbol"] else None,
                "history_count": history_count,
                "message": None if analysis else "이 종목은 실시간 데이터만 제공됩니다.",
            }
        )
        return jsonify(stock)
    finally:
        connection.close()


@app.route("/api/stock/<string:name>/fundamentals")
def api_stock_fundamentals(name):
    """저장된 펀더멘털이 없거나 만료 시 yfinance에서 기업 지표와 실적발표일을 온디맨드 조회합니다."""
    symbol = str(request.args.get("symbol") or "").strip().upper()
    if not symbol:
        connection = get_connection()
        try:
            user_wl = _load_watchlist(connection)
            analysis = _latest_analysis_map(connection).get(name)
            if analysis and analysis.get("fundamentals_json"):
                parsed = _parse_json_field(analysis.get("fundamentals_json"))
                if parsed:
                    return jsonify({"fundamentals": parsed, "source": "db"})
            symbol = (
                (analysis or {}).get("symbol")
                or user_wl.get(name, {}).get("symbol")
                or WATCHLIST.get(name, {}).get("symbol", "")
            )
        finally:
            connection.close()
    if not symbol or not SYMBOL_PATTERN.fullmatch(symbol):
        return jsonify({"error": "유효한 종목 코드가 필요합니다."}), 400

    now = time.time()
    with _cache_lock:
        cached = _fundamentals_cache.get(symbol)
    if cached and (now - cached["fetched_at"] < 1800):
        return jsonify({"fundamentals": cached["data"], "source": "cache"})

    from ml_stock import StockAIAgentV3
    data = StockAIAgentV3.fetch_fundamentals(symbol)
    with _cache_lock:
        _fundamentals_cache[symbol] = {"data": data, "fetched_at": now}
    return jsonify({"fundamentals": data, "source": "live"})


@app.route("/api/stock/<string:name>/t1-history")
def api_t1_history(name):
    from forecast_tracking import forecast_history, llm_decision_history
    horizon = request.args.get('horizon', default='1')
    if horizon not in ('1', '4', '7'):
        return jsonify({'error': '지원하지 않는 예측 기간'}), 400
    connection = get_connection()
    try:
        if not table_exists(connection, "analysis_log"):
            return jsonify({"history": [], "llm_history": [], "llm_summary": None})
        ml_hist = forecast_history(connection, name, int(horizon), unique_targets=True)
        llm_perf = llm_decision_history(
            connection, name, int(horizon), unique_targets=True, preloaded_history=ml_hist
        )
        return jsonify({
            "history": ml_hist,
            "llm_history": llm_perf["history"],
            "llm_summary": llm_perf["summary"],
        })
    finally:
        connection.close()


@app.route("/api/stock/<string:name>/ai")
def api_stock_ai(name):
    connection = get_connection()
    try:
        if not table_exists(connection, "persona_discussion_log"):
            return jsonify({"error": "AI 분석 결과가 없습니다. llm_stock.py를 먼저 실행하세요."}), 404

        analysis = _latest_analysis_map(connection).get(name)
        columns = {row[1] for row in connection.execute("PRAGMA table_info(persona_discussion_log)")}
        if not analysis or "analysis_id" not in columns:
            return jsonify({"error": "현재 ML 분석에 연결된 LLM 결과가 없습니다. LLM 분석을 실행하세요."}), 404
        latest_run = connection.execute(
            "SELECT run_id FROM persona_discussion_log WHERE ticker_name=? AND analysis_id=? ORDER BY id DESC LIMIT 1",
            (name, analysis["id"]),
        ).fetchone()
        if not latest_run:
            return jsonify({"error": "현재 ML 분석의 LLM 결과가 없습니다. 분석 대기 또는 실행 실패 상태입니다."}), 404
        rows = connection.execute(
            "SELECT * FROM persona_discussion_log WHERE ticker_name=? AND analysis_id=? AND run_id=? ORDER BY id",
            (name, analysis["id"], latest_run["run_id"]),
        ).fetchall()
        if not rows:
            return jsonify({"error": f"'{name}' AI 분석 결과가 없습니다."}), 404

        personas = []
        for row in rows:
            data = dict(row)
            raw_score = data.get("score")
            score = float(raw_score) if raw_score is not None else None
            if score is None:
                signal = "분석 실패"
            elif score > 0.1:
                signal = "매수"
            elif score < -0.1:
                signal = "매도"
            else:
                signal = "중립"
            personas.append(
                {
                    "persona": data.get("persona", ""),
                    "score": round(score, 3) if score is not None else None,
                    "signal": signal,
                    "opinion": data.get("opinion", ""),
                    "timestamp": data.get("timestamp", ""),
                }
            )

        final = next((item for item in personas if item["persona"] == "최종결정자"), None)
        final_row = next((dict(row) for row in rows if row["persona"] == "최종결정자"), {})
        complete_roles = {item["persona"] for item in personas if item["score"] is not None}
        status = final_row.get("analysis_status") or ("failed" if not final or final["score"] is None else
                 "partial" if not {"주식전문가", "뉴스기업전문가", "최종결정자"} <= complete_roles else "complete")
        try:
            sources = json.loads(analysis.get("news_sources_json") or "[]")
            if not isinstance(sources, list):
                sources = []
        except (TypeError, ValueError):
            sources = []
        return jsonify({
            "name": name,
            "personas": personas,
            "final": final,
            "status": status,
            "news_sources": sources,
            "analysis_scope": analysis.get("analysis_scope") or "official",
            "intraday_snapshot": _parse_json_field(analysis.get("intraday_snapshot_json")),
        })
    finally:
        connection.close()


def _build_ai_qa_snapshot(connection, name: str) -> str:
    """후속 Q&A·반론 검증용으로 최신 분석 스냅샷 요약 문자열을 구성합니다."""
    analysis = _latest_analysis_map(connection).get(name)
    if not analysis:
        return ""
    lines = [
        f"종목: {name} ({analysis.get('symbol', '')}) | 분석유형: {analysis.get('analysis_scope') or 'official'}",
        f"기준일: {analysis.get('data_date') or analysis.get('timestamp')} | 기준 종가: {analysis.get('last_close')}",
        f"RSI: {analysis.get('rsi')} ({analysis.get('trend')}) | 지지선: {analysis.get('support')} | 저항선: {analysis.get('resistance')} | 리스크: {analysis.get('risk_score')}/10",
        f"LSTM 예측: T+1={analysis.get('lstm_t1')}, T+4={analysis.get('lstm_t4')}, T+7={analysis.get('lstm_t7')}",
        f"TabPFN 예측: T+1={analysis.get('tabpfn_t1')}, T+4={analysis.get('tabpfn_t4')}, T+7={analysis.get('tabpfn_t7')}",
        f"앙상블 예측: T+1={analysis.get('ensemble_t1')}, T+4={analysis.get('ensemble_t4')}, T+7={analysis.get('ensemble_t7')}",
    ]
    snap = _parse_json_field(analysis.get("intraday_snapshot_json"))
    if isinstance(snap, dict):
        lines.append(
            f"장중 스냅샷({snap.get('snapshot_time')}): 현재가={snap.get('live_price')}, "
            f"등락={snap.get('day_change_pct')}%, VWAP={snap.get('vwap')}, 거래량배수={snap.get('volume_ratio_20d')}, "
            f"체크포인트={snap.get('tactical_cues')}"
        )
    fund = _parse_json_field(analysis.get("fundamentals_json"))
    if isinstance(fund, dict):
        f_items = [
            f"{k}={fund[k]}"
            for k in ("trailing_pe", "forward_pe", "price_to_book", "dividend_yield_pct", "fifty_two_week_pos_pct", "next_earnings_date", "earnings_d_day")
            if fund.get(k) is not None
        ]
        if f_items:
            lines.append("펀더멘털/실적일: " + ", ".join(f_items))
    val_payload = _model_validation_payload(analysis)
    for model_key in ("lstm", "tabpfn"):
        m = val_payload["models"].get(model_key)
        if not m:
            continue
        iv = m.get("prediction_intervals")
        if iv:
            lines.append(f"{model_key.upper()} 신뢰구간(10~90%): {json.dumps(iv, ensure_ascii=False)}")
        fi = m.get("feature_importance")
        if fi:
            lines.append(f"{model_key.upper()} XAI 기여도: {json.dumps(fi, ensure_ascii=False)}")
        if m.get("baseline_warning"):
            lines.append(f"{model_key.upper()} 경고: {m['baseline_warning']}")

    if table_exists(connection, "persona_discussion_log"):
        p_cols = {r[1] for r in connection.execute("PRAGMA table_info(persona_discussion_log)")}
        if "analysis_id" in p_cols:
            latest_run = connection.execute(
                "SELECT run_id FROM persona_discussion_log WHERE ticker_name=? AND analysis_id=? ORDER BY id DESC LIMIT 1",
                (name, analysis["id"]),
            ).fetchone()
            if latest_run:
                p_rows = connection.execute(
                    "SELECT persona, score, opinion FROM persona_discussion_log WHERE ticker_name=? AND analysis_id=? AND run_id=? ORDER BY id",
                    (name, analysis["id"], latest_run["run_id"]),
                ).fetchall()
                for row in p_rows:
                    lines.append(f"\n[{row['persona']} (점수 {row['score']})]\n{row['opinion']}")

    sources = _parse_json_field(analysis.get("news_sources_json")) or []
    if isinstance(sources, list) and sources:
        lines.append("\n[수집 기사]")
        for src in sources[:6]:
            lines.append(
                f"- {src.get('id')} ({src.get('source')}, {src.get('published')}): {src.get('title')} "
                f"| {(src.get('body') or '')[:300]}"
            )
    return "\n".join(lines)[:7000]


@app.route("/api/stock/<string:name>/ai/ask", methods=["POST"])
def api_stock_ai_ask(name):
    """저장된 최신 분석 스냅샷을 근거로 사용자 후속 질문·반론 검증에 답변합니다."""
    payload, error_response = _parse_local_json_request("AI 후속 질문은 로컬 환경에서만 가능합니다.")
    if error_response:
        return error_response
    question = str(payload.get("question") or "").strip()
    mode = str(payload.get("mode") or "simple").strip().lower()
    if not question or len(question) > 500:
        return jsonify({"error": "질문은 1~500자 이내로 입력하세요."}), 400
    if mode not in ("simple", "professional"):
        return jsonify({"error": "분석 모드는 simple 또는 professional이어야 합니다."}), 400

    connection = get_connection()
    try:
        snapshot = _build_ai_qa_snapshot(connection, name)
    finally:
        connection.close()
    if not snapshot:
        return jsonify({"error": "저장된 분석 결과가 없습니다. 먼저 이 종목의 AI 분석을 실행하세요."}), 404

    from llm_stock import MarketAgentSimulator
    try:
        sim = MarketAgentSimulator(
            expert_model=os.environ.get("OLLAMA_EXPERT_MODEL", "gemma4:12b"),
            decision_model=os.environ.get("OLLAMA_DECISION_MODEL", "gemma4:12b"),
            analysis_mode=mode,
            nvidia_model=os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    answer = sim.answer_followup_question(name, question, snapshot)
    if not answer:
        detail = getattr(sim, "last_error", "") or "Ollama 실행 여부 또는 NVIDIA 토큰을 확인하세요."
        return jsonify({"error": f"LLM 응답 실패: {detail}"}), 502
    return jsonify({
        "name": name,
        "question": question,
        "answer": answer,
        "mode": mode,
        "model": sim.nvidia_model if mode == "professional" else sim.decision_model,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    })


@app.route("/api/schedule", methods=["GET", "POST"])
def api_schedule():
    """관심종목 정기 자동 분석 스케줄을 조회·수정합니다."""
    if request.method == "GET":
        connection = get_connection()
        try:
            return jsonify(_get_schedule_state(connection))
        finally:
            connection.close()

    payload, error_response = _parse_local_json_request("예약 분석 설정 변경은 로컬 환경에서만 가능합니다.")
    if error_response:
        return error_response
    enabled = bool(payload.get("enabled", False))
    run_time = str(payload.get("run_time") or "16:10").strip()
    mode = str(payload.get("mode") or "simple").strip().lower()
    if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", run_time):
        return jsonify({"error": "실행 시각은 HH:MM (00:00~23:59) 형식이어야 합니다."}), 400
    if mode not in ("simple", "professional"):
        return jsonify({"error": "분석 모드는 simple 또는 professional이어야 합니다."}), 400

    connection = get_connection()
    try:
        _init_schedule_table(connection)
        connection.execute(
            """
            UPDATE analysis_schedule
            SET enabled = ?, run_time = ?, mode = ?, updated_at = ?
            WHERE id = 1
            """,
            (1 if enabled else 0, run_time, mode, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        connection.commit()
        return jsonify(_get_schedule_state(connection))
    finally:
        connection.close()


def _analysis_job_snapshot():
    """현재 실행 작업 + 대기열 + 최근 완료 이력을 스냅샷으로 반환합니다(_analysis_job_lock 보유 상태에서 호출)."""
    return {
        **_analysis_job,
        "queue": [dict(item) for item in _analysis_queue],
        "queue_length": len(_analysis_queue),
        "recent_completed": [dict(item) for item in _analysis_recent[-5:]],
    }


def _run_analysis_job(name, symbol, mode, scope="official"):
    """별도 Python 프로세스에서 한 종목을 분석하고 단계별 진행 상황을 보관합니다."""
    global _analysis_job
    scope = scope if scope in ("official", "intraday") else "official"
    command = [
        sys.executable, "-X", "utf8", "-B", "-u", os.path.join(BASE_DIR, "llm_stock.py"),
        "--mode", mode, "--scope", scope, "--name", name, "--symbol", symbol,
    ]
    child_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        with subprocess.Popen(
            command, cwd=BASE_DIR, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            for line in process.stdout:
                message = line.strip()
                if message:
                    try:
                        print(f"[분석 작업] {message}")
                    except UnicodeEncodeError:
                        print(f"[분석 작업] {message.encode('ascii', 'ignore').decode('ascii')}")
                    step_match = STEP_MARKER_PATTERN.search(message)
                    with _analysis_job_lock:
                        if step_match:
                            _analysis_job["step_index"] = int(step_match.group(1))
                            _analysis_job["total_steps"] = int(step_match.group(2))
                            _analysis_job["step_label"] = step_match.group(3)[:120]
                        if not message.startswith("Traceback"):
                            _analysis_job["message"] = message[:200]
            code = process.wait()
        status = "complete" if code == 0 else "failed"
        message = "분석 완료" if code == 0 else f"분석 프로세스 종료 코드 {code}; 서버 로그를 확인하세요."
        if code == 0:
            connection = get_connection()
            try:
                if _latest_persona_map(connection).get(name, {}).get("analysis_status") == "partial":
                    status, message = "partial", "일부 전문가 분석 실패 · 결과 확인 필요"
            finally:
                connection.close()
        with _analysis_job_lock:
            _analysis_job["status"] = status
            _analysis_job["message"] = message
            if status in ("complete", "partial"):
                _analysis_job["step_index"] = _analysis_job.get("total_steps", len(ANALYSIS_STEPS))
                _analysis_job["step_label"] = message
            _analysis_recent.append({
                "name": name,
                "symbol": symbol,
                "mode": mode,
                "scope": scope,
                "status": status,
                "message": message,
                "finished_at": datetime.now().strftime("%H:%M:%S"),
            })
            if len(_analysis_recent) > 20:
                del _analysis_recent[:-20]
    except Exception as exc:
        with _analysis_job_lock:
            _analysis_job["status"] = "failed"
            _analysis_job["message"] = f"분석 시작 실패: {exc}"


def _drain_analysis_queue():
    """단일 워커 스레드에서 대기열 작업을 순차 처리합니다(GPU 메모리·SQLite 충돌 방지)."""
    global _analysis_job, _analysis_worker_thread
    while True:
        with _analysis_job_lock:
            if _analysis_job.get("status") == "running":
                # 첫 작업은 이미 running으로 세팅되어 진입합니다.
                item = {
                    "name": _analysis_job["name"],
                    "symbol": _analysis_job["symbol"],
                    "mode": _analysis_job["mode"],
                    "scope": _analysis_job.get("scope", "official"),
                }
            elif _analysis_queue:
                item = _analysis_queue.pop(0)
                _analysis_job = {
                    "status": "running",
                    "name": item["name"],
                    "symbol": item["symbol"],
                    "mode": item["mode"],
                    "scope": item["scope"],
                    "message": f"{item['name']}({item['symbol']}) 분석 프로세스를 시작하는 중...",
                    "step_index": 0,
                    "total_steps": len(ANALYSIS_STEPS),
                    "step_label": "분석 프로세스 시작 중...",
                    "steps": ANALYSIS_STEPS,
                }
            else:
                _analysis_worker_thread = None
                return
        _run_analysis_job(item["name"], item["symbol"], item["mode"], item["scope"])
        # 완료 후 대기열에 남은 작업이 없으면 워커 종료
        with _analysis_job_lock:
            if not _analysis_queue:
                _analysis_worker_thread = None
                return


def _enqueue_analysis_items(items):
    """중복 실행을 제외하고 분석 작업들을 큐에 등록한 뒤 워커 스레드를 가동합니다."""
    global _analysis_job, _analysis_worker_thread
    enqueued = 0
    skipped = 0
    need_worker = False
    with _analysis_job_lock:
        active_symbols = set()
        if _analysis_job.get("status") == "running" and _analysis_job.get("symbol"):
            active_symbols.add(_analysis_job["symbol"])
        for q_item in _analysis_queue:
            active_symbols.add(q_item["symbol"])

        for item in items:
            sym = item["symbol"]
            if sym in active_symbols:
                skipped += 1
                continue
            active_symbols.add(sym)
            enqueued += 1
            if _analysis_job.get("status") != "running" and not _analysis_queue and not need_worker:
                _analysis_job = {
                    "status": "running",
                    "name": item["name"],
                    "symbol": sym,
                    "mode": item["mode"],
                    "scope": item["scope"],
                    "message": f"{item['name']}({sym}) 분석 프로세스를 시작하는 중...",
                    "step_index": 0,
                    "total_steps": len(ANALYSIS_STEPS),
                    "step_label": "분석 프로세스 시작 중...",
                    "steps": ANALYSIS_STEPS,
                }
                need_worker = True
            else:
                _analysis_queue.append(item)
                worker_alive = (
                    _analysis_worker_thread is not None
                    and getattr(_analysis_worker_thread, "is_alive", lambda: True)()
                )
                if not worker_alive:
                    need_worker = True

        if need_worker:
            worker = threading.Thread(target=_drain_analysis_queue, name="analysis-queue-worker", daemon=True)
            _analysis_worker_thread = worker
            worker.start()

    return enqueued, skipped


def _parse_local_json_request(forbidden_message, allow_empty=False):
    """로컬 전용 JSON POST 요청의 출처·형식을 공통 검증합니다."""
    if request.remote_addr not in ("127.0.0.1", "::1"):
        return None, (jsonify({"error": forbidden_message}), 403)
    if not allow_empty and not request.is_json:
        return None, (jsonify({"error": "JSON 요청이 필요합니다."}), 415)
    payload = request.get_json(silent=True)
    if payload is None:
        if allow_empty:
            return {}, None
        return None, (jsonify({"error": "JSON 객체가 필요합니다."}), 400)
    if not isinstance(payload, dict):
        return None, (jsonify({"error": "JSON 객체가 필요합니다."}), 400)
    return payload, None


def _resolve_scope(raw_scope, symbol):
    scope = str(raw_scope or "official").strip().lower()
    if scope == "auto":
        return market_session_status(symbol)["recommended_scope"]
    if scope in ("official", "intraday"):
        return scope
    return None


@app.route("/api/analysis-job", methods=["GET", "POST"])
def api_analysis_job():
    if request.method == "GET":
        with _analysis_job_lock:
            return jsonify(_analysis_job_snapshot())
    payload, error_response = _parse_local_json_request("분석 시작은 이 컴퓨터에서만 가능합니다.")
    if error_response:
        return error_response

    mode = payload.get("mode")
    if mode not in ("simple", "professional"):
        return jsonify({"error": "분석 모드는 simple 또는 professional이어야 합니다."}), 400

    # 1) 관심종목 일괄 분석 또는 다중 항목 큐 등록
    if payload.get("all_watchlist") or isinstance(payload.get("items"), list):
        raw_scope = payload.get("scope", "auto")
        if str(raw_scope).strip().lower() not in ("official", "intraday", "auto"):
            return jsonify({"error": "분석 유형은 official, intraday, auto 중 하나여야 합니다."}), 400
        raw_items = []
        if payload.get("all_watchlist"):
            conn = get_connection()
            try:
                wl = _load_watchlist(conn)
            finally:
                conn.close()
            raw_items = [{"name": n, "symbol": m["symbol"]} for n, m in wl.items()]
        else:
            raw_items = payload.get("items") or []
        validated = []
        for entry in raw_items[:30]:
            if not isinstance(entry, dict):
                continue
            item_name = str(entry.get("name") or "").strip()[:100]
            item_sym = str(entry.get("symbol") or "").strip().upper()
            if not item_sym and item_name in WATCHLIST:
                item_sym = WATCHLIST[item_name]["symbol"]
            if not item_name or not item_sym or not SYMBOL_PATTERN.fullmatch(item_sym):
                continue
            resolved_scope = _resolve_scope(entry.get("scope", raw_scope), item_sym)
            if not resolved_scope:
                continue
            validated.append({"name": item_name, "symbol": item_sym, "mode": mode, "scope": resolved_scope})
        if not validated:
            return jsonify({"error": "큐에 등록할 유효한 종목이 없습니다."}), 400
        try:
            enqueued, skipped = _enqueue_analysis_items(validated)
        except Exception as exc:
            return jsonify({"error": f"일괄 분석 시작 실패: {exc}"}), 500
        with _analysis_job_lock:
            snap = _analysis_job_snapshot()
        return jsonify({**snap, "enqueued": enqueued, "skipped": skipped}), 202

    # 2) 단일 종목 분석 (진행 중이면 대기열에 등록, 같은 종목 중복이면 409)
    name = str(payload.get("name") or "").strip()[:100]
    raw_symbol = str(payload.get("symbol") or "").strip().upper()
    if not raw_symbol and name in WATCHLIST:
        raw_symbol = WATCHLIST[name]["symbol"]
    if not name or not raw_symbol or not SYMBOL_PATTERN.fullmatch(raw_symbol):
        return jsonify({"error": "유효한 종목명·심볼이 필요합니다."}), 400
    resolved_scope = _resolve_scope(payload.get("scope", "official"), raw_symbol)
    if not resolved_scope:
        return jsonify({"error": "분석 유형은 official, intraday, auto 중 하나여야 합니다."}), 400

    try:
        enqueued, skipped = _enqueue_analysis_items([
            {"name": name, "symbol": raw_symbol, "mode": mode, "scope": resolved_scope}
        ])
    except Exception as exc:
        with _analysis_job_lock:
            _analysis_job["status"] = "failed"
            _analysis_job["message"] = f"분석 작업 시작 실패: {exc}"
            snap = _analysis_job_snapshot()
        return jsonify(snap), 500

    with _analysis_job_lock:
        snap = _analysis_job_snapshot()
    if enqueued == 0 and skipped > 0:
        return jsonify({"error": f"{name}({raw_symbol})은(는) 이미 실행 중이거나 대기열에 등록되어 있습니다.", **snap}), 409
    return jsonify({**snap, "queued": snap.get("symbol") != raw_symbol, "enqueued": enqueued}), 202


@app.route("/api/analysis-job/queue", methods=["DELETE"])
def api_analysis_queue_clear():
    """대기열의 미실행 항목 전체 또는 특정 심볼을 취소합니다."""
    if request.remote_addr not in ("127.0.0.1", "::1"):
        return jsonify({"error": "대기열 취소는 로컬 환경에서만 가능합니다."}), 403
    target_symbol = str(request.args.get("symbol") or "").strip().upper()
    with _analysis_job_lock:
        before = len(_analysis_queue)
        if target_symbol:
            _analysis_queue[:] = [item for item in _analysis_queue if item["symbol"] != target_symbol]
        else:
            _analysis_queue.clear()
        removed = before - len(_analysis_queue)
        snap = _analysis_job_snapshot()
    return jsonify({**snap, "removed": removed})


@app.route("/api/market-session/<string:symbol>")
def api_market_session(symbol):
    symbol = symbol.strip().upper()
    if not SYMBOL_PATTERN.fullmatch(symbol):
        return jsonify({"error": "올바른 종목 코드가 필요합니다."}), 400
    return jsonify(market_session_status(symbol))


# ---------------------------------------------------------------------------
# 가상 모의투자 (Paper Trading) API
# ---------------------------------------------------------------------------
FX_TICKERS = {
    "USD": "KRW=X",
    "JPY": "JPYKRW=X",
    "HKD": "HKDKRW=X",
    "GBP": "GBPKRW=X",
    "CAD": "CADKRW=X",
    "EUR": "EURKRW=X",
}


def _get_fx_rate(currency):
    """통화별 대원화(KRW) 환율을 조회·캐시합니다(10분 TTL)."""
    cur = (currency or "KRW").upper()
    if cur == "KRW":
        return 1.0
    now = time.time()
    cached = _fx_cache.get(cur)
    if cached and now - cached["fetched_at"] < 600:
        return cached["rate"]

    rate = None
    ticker_sym = FX_TICKERS.get(cur)
    if ticker_sym:
        try:
            history = yf.Ticker(ticker_sym).history(period="5d", interval="1d")
            if not history.empty:
                rate = _to_float(history["Close"].dropna().iloc[-1])
        except Exception as exc:
            app.logger.warning("%s/KRW 환율 조회 실패: %s", cur, exc)
    if rate is None and cur == "USD":
        conn = get_connection()
        try:
            if table_exists(conn, "analysis_log"):
                row = conn.execute(
                    "SELECT usd_krw FROM analysis_log WHERE usd_krw IS NOT NULL ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if row:
                    rate = _to_float(row["usd_krw"])
        finally:
            conn.close()
    if rate is None or rate <= 0:
        rate = paper_trading.DEFAULT_FX_RATES.get(cur, paper_trading.DEFAULT_USD_KRW)
    _fx_cache[cur] = {"rate": float(rate), "fetched_at": now}
    return float(rate)


def _get_usd_krw_rate():
    """USD/KRW 환율을 반환합니다(하위 호환 래퍼)."""
    return _get_fx_rate("USD")


def _get_fx_rates_for(currencies):
    """요청된 통화 집합(+USD 기본 포함)의 최신 환율 사전을 반환합니다."""
    rates = {"KRW": 1.0, "USD": _get_usd_krw_rate()}
    for cur in currencies:
        code = (cur or "KRW").upper()
        if code not in rates:
            rates[code] = _get_fx_rate(code)
    return rates


def _resolve_live_price(symbol, name, currency, exchange="", force_refresh=False):
    """최신 체결 가격을 조회합니다. force_refresh=True면 캐시보다 실시간 시세를 우선합니다."""
    symbol = symbol.upper()
    if not force_refresh:
        with _cache_lock:
            cached = _price_cache.get(symbol)
        if cached and cached.get("price"):
            return float(cached["price"])
    try:
        quote = _quote_for(name, {"symbol": symbol, "currency": currency, "exchange": exchange})
        if quote and quote.get("price"):
            with _cache_lock:
                _price_cache[symbol] = quote
            return float(quote["price"])
    except Exception as exc:
        app.logger.warning("%s 실시간 시세 조회 실패: %s", symbol, exc)
    if force_refresh:
        with _cache_lock:
            cached = _price_cache.get(symbol)
        if cached and cached.get("price"):
            return float(cached["price"])
    return None


@app.route("/api/paper/portfolio")
def api_paper_portfolio():
    connection = get_connection()
    try:
        paper_trading.init_paper_tables(connection)
        pos_rows = connection.execute(
            "SELECT symbol, name, currency FROM paper_positions"
        ).fetchall()
        live_prices = {}
        with _cache_lock:
            for symbol, quote in _price_cache.items():
                if quote.get("price") is not None:
                    live_prices[symbol] = quote["price"]
        currencies = {"USD"}
        for row in pos_rows:
            sym = row["symbol"]
            currencies.add(row["currency"])
            _register_dynamic_stock(row["name"], sym, row["currency"], "")
            if sym not in live_prices:
                price = _resolve_live_price(sym, row["name"], row["currency"])
                if price is not None:
                    live_prices[sym] = price
        fx_rates = _get_fx_rates_for(currencies)
        return jsonify(paper_trading.get_portfolio_summary(connection, live_prices, fx_rates=fx_rates))
    finally:
        connection.close()


@app.route("/api/paper/order", methods=["POST"])
def api_paper_order():
    payload, error_response = _parse_local_json_request("모의투자 주문은 로컬 환경에서만 가능합니다.")
    if error_response:
        return error_response

    symbol = str(payload.get("symbol") or "").strip().upper()
    name = str(payload.get("name") or symbol).strip()[:100]
    side = str(payload.get("side") or "").strip().lower()
    quantity = payload.get("quantity")
    memo = str(payload.get("memo") or "").strip()[:200]
    currency = str(payload.get("currency") or _currency_for_symbol(symbol)).strip().upper()[:8]
    if not symbol or not SYMBOL_PATTERN.fullmatch(symbol):
        return jsonify({"error": "올바른 종목 코드가 필요합니다."}), 400

    price = _resolve_live_price(symbol, name, currency, force_refresh=True)
    if price is None:
        price = _to_float(payload.get("price"))
    if price is None or price <= 0:
        return jsonify({"error": "현재 시세를 가져올 수 없어 주문을 체결할 수 없습니다."}), 400

    fx_rates = _get_fx_rates_for({currency, "USD"})
    with _paper_order_lock:
        connection = get_connection()
        try:
            ai_persona = _latest_persona_map(connection).get(name) or {}
            ai_score = ai_persona.get("score")
            trade = paper_trading.execute_order(
                connection,
                symbol=symbol,
                name=name,
                side=side,
                quantity=quantity,
                price=price,
                currency=currency,
                fx_rates=fx_rates,
                memo=memo,
                ai_score=ai_score,
            )
            _register_dynamic_stock(name, symbol, currency, "")
            with _cache_lock:
                live_prices = {s: q["price"] for s, q in _price_cache.items() if q.get("price") is not None}
            live_prices[symbol] = price
            pos_currencies = {
                row["currency"]
                for row in connection.execute("SELECT DISTINCT currency FROM paper_positions").fetchall()
            }
            if pos_currencies - set(fx_rates):
                fx_rates = _get_fx_rates_for(pos_currencies | {currency, "USD"})
            portfolio = paper_trading.get_portfolio_summary(connection, live_prices, fx_rates=fx_rates)
            return jsonify({"trade": trade, "portfolio": portfolio}), 201
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        finally:
            connection.close()


@app.route("/api/paper/pending-order", methods=["POST"])
def api_paper_pending_order():
    """지정가 매수 · 목표가 익절 · 손절 예약 주문을 등록합니다."""
    payload, error_response = _parse_local_json_request("예약 주문은 로컬 환경에서만 가능합니다.")
    if error_response:
        return error_response
    symbol = str(payload.get("symbol") or "").strip().upper()
    name = str(payload.get("name") or symbol).strip()[:100]
    trigger_type = str(payload.get("trigger_type") or "").strip().lower()
    target_price = payload.get("target_price")
    quantity = payload.get("quantity")
    memo = str(payload.get("memo") or "").strip()[:200]
    currency = str(payload.get("currency") or _currency_for_symbol(symbol)).strip().upper()[:8]
    if not symbol or not SYMBOL_PATTERN.fullmatch(symbol):
        return jsonify({"error": "올바른 종목 코드가 필요합니다."}), 400

    with _paper_order_lock:
        connection = get_connection()
        try:
            order = paper_trading.create_pending_order(
                connection,
                symbol=symbol,
                name=name,
                trigger_type=trigger_type,
                target_price=target_price,
                quantity=quantity,
                currency=currency,
                memo=memo,
            )
            _register_dynamic_stock(name, symbol, currency, "")
            with _cache_lock:
                live_prices = {s: q["price"] for s, q in _price_cache.items() if q.get("price") is not None}
            fx_rates = _get_fx_rates_for({currency, "USD"})
            portfolio = paper_trading.get_portfolio_summary(connection, live_prices, fx_rates=fx_rates)
            return jsonify({"order": order, "portfolio": portfolio}), 201
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        finally:
            connection.close()


@app.route("/api/paper/pending-order/<int:order_id>", methods=["DELETE"])
def api_paper_pending_order_cancel(order_id):
    if request.remote_addr not in ("127.0.0.1", "::1"):
        return jsonify({"error": "예약 주문 취소는 로컬 환경에서만 가능합니다."}), 403
    with _paper_order_lock:
        connection = get_connection()
        try:
            ok = paper_trading.cancel_pending_order(connection, order_id)
            if not ok:
                return jsonify({"error": "취소할 대기 주문이 없습니다."}), 404
            with _cache_lock:
                live_prices = {s: q["price"] for s, q in _price_cache.items() if q.get("price") is not None}
            fx_rates = _get_fx_rates_for({"USD"})
            portfolio = paper_trading.get_portfolio_summary(connection, live_prices, fx_rates=fx_rates)
            return jsonify({"cancelled": order_id, "portfolio": portfolio})
        finally:
            connection.close()


@app.route("/api/paper/reset", methods=["POST"])
def api_paper_reset():
    payload, error_response = _parse_local_json_request(
        "계좌 초기화는 로컬 환경에서만 가능합니다.", allow_empty=True
    )
    if error_response:
        return error_response
    initial_cash = payload.get("initial_cash", paper_trading.DEFAULT_INITIAL_CASH)
    with _paper_order_lock:
        connection = get_connection()
        try:
            paper_trading.reset_account(connection, initial_cash=initial_cash)
            fx_rates = _get_fx_rates_for({"USD"})
            return jsonify(paper_trading.get_portfolio_summary(connection, {}, fx_rates=fx_rates))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        finally:
            connection.close()


# ---------------------------------------------------------------------------
# 실시간 API (동일 포트)
# ---------------------------------------------------------------------------
@app.route("/api/live/watchlist")
def api_live_watchlist():
    connection = get_connection()
    try:
        analyses = _latest_analysis_map(connection)
        personas = _latest_persona_map(connection)
        return jsonify(
            {
                "stocks": [
                    _stock_payload(name, analyses.get(name), personas.get(name), include_validation=False)
                    for name in WATCHLIST
                ],
                "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    finally:
        connection.close()


@app.route("/api/live/candles/<string:symbol>")
def api_live_candles(symbol):
    symbol = symbol.upper()
    if not SYMBOL_PATTERN.fullmatch(symbol):
        return jsonify({"error": f"올바르지 않은 종목 코드입니다: {symbol}"}), 400

    interval = request.args.get("interval", "1d")
    if interval not in INTERVAL_MAP:
        return jsonify({"error": f"지원하지 않는 구간입니다: {interval}"}), 400

    known_name = SYMBOL_TO_NAME.get(symbol)
    known_meta = WATCHLIST.get(known_name, {}) if known_name else {}
    name = known_name or request.args.get("name", symbol).strip()[:100] or symbol
    currency = known_meta.get("currency") or request.args.get(
        "currency", _currency_for_symbol(symbol)
    ).upper()[:8]
    exchange = known_meta.get("exchange") or request.args.get(
        "exchange", ""
    ).strip()[:40]
    meta = {
        "symbol": symbol,
        "currency": currency,
        "exchange": exchange,
    }
    if not known_name:
        _register_dynamic_stock(name, symbol, currency, exchange)

    cache_key = (symbol, interval)
    with _cache_lock:
        cached = _candle_cache.get(cache_key)
        quote = dict(_price_cache.get(symbol, {}))
    if not quote:
        try:
            quote = _quote_for(name, meta) or {}
            if quote:
                with _cache_lock:
                    _price_cache[symbol] = quote
        except Exception as exc:
            app.logger.warning("%s 검색 종목 시세 조회 실패: %s", symbol, exc)
    if cached and time.time() - cached["saved_at"] < 20:
        return jsonify({**cached["payload"], "meta": quote, "cached": True})

    period, yf_interval = INTERVAL_MAP[interval]
    try:
        frame = yf.Ticker(symbol).history(
            period=period,
            interval=yf_interval,
            prepost=yf_interval != "1d",
            auto_adjust=True,
        )
        if frame.empty:
            return jsonify({"symbol": symbol, "interval": interval, "candles": [], "meta": quote})

        candles = _frame_to_candles(_calculate_indicators(frame))
        payload = {
            "symbol": symbol,
            "interval": interval,
            "candles": candles,
            "meta": quote,
            "count": len(candles),
        }
        with _cache_lock:
            _candle_cache[cache_key] = {"saved_at": time.time(), "payload": payload}
            if interval == "1d":
                spark_vals = [round(float(c["c"]), 4) for c in candles[-14:] if c.get("c") is not None]
                if len(spark_vals) >= 2:
                    _sparkline_cache[symbol] = {"values": spark_vals, "fetched_at": time.time()}
        return jsonify(payload)
    except Exception as exc:
        app.logger.exception("캔들 데이터 조회 실패")
        return jsonify({"error": str(exc)}), 502


@app.route("/api/live/stream")
def api_live_stream():
    def generate():
        yield "retry: 6000\n\n"
        while True:
            with _cache_lock:
                snapshot = list(_price_cache.values())
            yield f"data: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
            time.sleep(5)

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    start_price_poller()
    print("=" * 60)
    print("  Stock AI 통합 대시보드")
    print(f"  DB  : {DB_PATH}")
    print(f"  URL : http://localhost:{PORT}")
    print("=" * 60)
    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=os.environ.get("FLASK_DEBUG") == "1",
        threaded=True,
        use_reloader=False,
    )

