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
from datetime import datetime

import pandas as pd
import requests as http_requests
import yfinance as yf
from flask import Flask, Response, jsonify, request, send_from_directory

from database import DB_PATH, connect_db, table_exists
import paper_trading


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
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
_dynamic_watchlist = {}
_cache_lock = threading.Lock()
_paper_order_lock = threading.Lock()
_poll_thread = None
_analysis_job_lock = threading.Lock()
_analysis_job = {"status": "idle", "name": None, "symbol": None, "mode": None, "message": ""}
_fx_cache = {}  # {currency: {"rate": float, "fetched_at": float}}
SYMBOL_PATTERN = re.compile(r"^[A-Z0-9.^=-]{1,24}$")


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

        # 보유 중인 모의투자 종목도 서버 재시작 직후부터 실시간 폴링 대상에 포함합니다.
        try:
            conn_poll = get_connection()
            try:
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
            finally:
                conn_poll.close()
        except Exception as exc:
            print(f"[실시간 시세] 모의투자 보유 종목 조회 실패: {exc}")

        targets = list(WATCHLIST.items()) + dynamic_items
        seen_symbols = set()
        for name, meta in targets:
            if meta["symbol"] in seen_symbols:
                continue
            seen_symbols.add(meta["symbol"])
            try:
                quote = _quote_for(name, meta)
                if quote:
                    with _cache_lock:
                        _price_cache[meta["symbol"]] = quote
            except Exception as exc:
                print(f"[실시간 시세] {meta['symbol']} 조회 실패: {exc}")
        time.sleep(POLL_INTERVAL)


def start_price_poller():
    """개발 재로더에서도 폴링 스레드가 중복 생성되지 않도록 보호한다."""
    global _poll_thread
    if _poll_thread and _poll_thread.is_alive():
        return
    _poll_thread = threading.Thread(target=_poll_prices, name="stock-price-poller", daemon=True)
    _poll_thread.start()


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

    warnings = [
        metrics["baseline_warning"]
        for metrics in models.values()
        if metrics.get("baseline_warning")
    ]
    return {
        "models": models,
        "warnings": warnings,
        "has_warning": bool(warnings),
    }


def _stock_payload(name, analysis=None, persona=None):
    analysis = analysis or {}
    persona = persona or {}
    watch = WATCHLIST.get(name, {})
    symbol = analysis.get("symbol") or watch.get("symbol", "")

    with _cache_lock:
        quote = dict(_price_cache.get(symbol, {}))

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
        "model_validation": _model_validation_payload(analysis),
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

    # ── DB에서 분석 이력이 있는 동적 종목도 바로 찾고 표시할 수 있도록 조회합니다.
    analyzed_names = set()
    conn_search = get_connection()
    try:
        analyzed_names = set(_latest_analysis_map(conn_search).keys())
    finally:
        conn_search.close()

    def add_result(name, symbol, exchange, quote_type="EQUITY"):
        symbol = str(symbol or "").strip().upper()
        if not SYMBOL_PATTERN.fullmatch(symbol) or symbol in seen_symbols:
            return
        tracked_name = SYMBOL_TO_NAME.get(symbol)
        final_name = tracked_name or str(name or symbol)
        results.append(
            {
                "name": final_name,
                "symbol": symbol,
                "exchange": str(exchange or ""),
                "currency": _currency_for_symbol(symbol),
                "quote_type": quote_type,
                "tracked": tracked_name is not None or final_name in analyzed_names,
                "search_result": True,
            }
        )
        seen_symbols.add(symbol)

    # 기존 관심 종목은 한글 일부 검색도 바로 찾을 수 있게 먼저 확인합니다.
    lowered_query = query.casefold()
    for name, meta in WATCHLIST.items():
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
                meta["symbol"] in _price_cache for meta in WATCHLIST.values()
            )
            search_live_count = len(_dynamic_watchlist)
        return jsonify(
            {
                "has_analysis": has_analysis,
                "has_persona": has_persona,
                "analysis_count": analysis_count,
                "persona_count": persona_count,
                "live_count": live_count,
                "watchlist_count": len(WATCHLIST),
                "search_live_count": search_live_count,
                "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    finally:
        connection.close()


@app.route("/api/stocks")
def api_stocks():
    connection = get_connection()
    try:
        analyses = _latest_analysis_map(connection)
        personas = _latest_persona_map(connection)
        names = list(WATCHLIST)
        names.extend(sorted((set(analyses) | set(personas)) - set(names)))
        stocks = [
            _stock_payload(name, analyses.get(name), personas.get(name))
            for name in names
        ]
        return jsonify({"stocks": stocks})
    finally:
        connection.close()


@app.route("/api/stock/<string:name>")
def api_stock_detail(name):
    connection = get_connection()
    try:
        analyses = _latest_analysis_map(connection)
        personas = _latest_persona_map(connection)
        analysis = analyses.get(name)
        persona = personas.get(name)
        if name not in WATCHLIST and not analysis and not persona:
            return jsonify({"error": f"종목 '{name}' 데이터가 없습니다."}), 404

        history_count = (
            connection.execute(
                "SELECT COUNT(*) FROM analysis_log WHERE name=?", (name,)
            ).fetchone()[0]
            if analysis
            else 0
        )

        stock = _stock_payload(name, analysis, persona)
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
        latest["model_validation"] = stock["model_validation"]
        stock.update(
            {
                "latest": latest,
                "history_count": history_count,
                "message": None if analysis else "이 종목은 실시간 데이터만 제공됩니다.",
            }
        )
        return jsonify(stock)
    finally:
        connection.close()


@app.route("/api/stock/<string:name>/t1-history")
def api_t1_history(name):
    from forecast_tracking import forecast_history
    horizon = request.args.get('horizon', default='1')
    if horizon not in ('1', '4', '7'):
        return jsonify({'error': '지원하지 않는 예측 기간'}), 400
    connection = get_connection()
    try:
        if not table_exists(connection, "analysis_log"):
            return jsonify({"history": []})
        return jsonify({"history": forecast_history(connection, name, int(horizon), unique_targets=True)})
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
        return jsonify({"name": name, "personas": personas, "final": final, "status": status, "news_sources": sources})
    finally:
        connection.close()


def _run_analysis_job(name, symbol, mode):
    """별도 Python 프로세스에서 한 종목을 분석하고 진행 상황을 보관합니다."""
    global _analysis_job
    command = [
        sys.executable, "-X", "utf8", "-B", "-u", os.path.join(BASE_DIR, "llm_stock.py"),
        "--mode", mode, "--name", name, "--symbol", symbol,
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
                    with _analysis_job_lock:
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
    except Exception as exc:
        with _analysis_job_lock:
            _analysis_job["status"] = "failed"
            _analysis_job["message"] = f"분석 시작 실패: {exc}"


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


@app.route("/api/analysis-job", methods=["GET", "POST"])
def api_analysis_job():
    global _analysis_job
    if request.method == "GET":
        with _analysis_job_lock:
            return jsonify(dict(_analysis_job))
    payload, error_response = _parse_local_json_request("분석 시작은 이 컴퓨터에서만 가능합니다.")
    if error_response:
        return error_response
    name = str(payload.get("name") or "").strip()[:100]
    mode = payload.get("mode")
    raw_symbol = str(payload.get("symbol") or "").strip().upper()
    if not raw_symbol and name in WATCHLIST:
        raw_symbol = WATCHLIST[name]["symbol"]
    if not name or not raw_symbol or not SYMBOL_PATTERN.fullmatch(raw_symbol) or mode not in ("simple", "professional"):
        return jsonify({"error": "유효한 종목명·심볼 또는 분석 모드가 필요합니다."}), 400
    with _analysis_job_lock:
        if _analysis_job["status"] == "running":
            return jsonify({"error": "다른 분석이 진행 중입니다.", **_analysis_job}), 409
        _analysis_job = {
            "status": "running", "name": name, "symbol": raw_symbol, "mode": mode,
            "message": f"{name}({raw_symbol}) 분석 프로세스를 시작하는 중...",
        }
    try:
        threading.Thread(target=_run_analysis_job, args=(name, raw_symbol, mode), daemon=True).start()
    except Exception as exc:
        with _analysis_job_lock:
            _analysis_job["status"] = "failed"
            _analysis_job["message"] = f"분석 작업 시작 실패: {exc}"
        return jsonify(dict(_analysis_job)), 500
    return jsonify(dict(_analysis_job)), 202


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
            trade = paper_trading.execute_order(
                connection,
                symbol=symbol,
                name=name,
                side=side,
                quantity=quantity,
                price=price,
                currency=currency,
                fx_rates=fx_rates,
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
                    _stock_payload(name, analyses.get(name), personas.get(name))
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

