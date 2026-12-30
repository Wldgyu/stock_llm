# -*- coding: utf-8 -*-
"""
ml_stock.py
───────────────────────────────────────────────────────────────────
[역할] 머신러닝 학습 및 분석 엔진
  - LSTMModel       : PyTorch 기반 LSTM 가격 예측 모델
  - StockAIAgentV3  : 데이터 수집 / 뉴스 수집 / 백테스트 / 예측 / 시각화
  - run_and_return(): llm_stock.py 에서 import 하여 결과를 딕셔너리로 받음

[단독 실행 시] python ml_stock.py
"""

from contextlib import closing
from datetime import datetime, time as clock_time, timedelta, timezone
from html import unescape
from zoneinfo import ZoneInfo

import gc
import warnings
import traceback
import urllib.parse
import os
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import pandas_ta_classic as ta
except ImportError:
    import pandas_ta as ta
import yfinance as yf
import feedparser

try:
    import trafilatura
    from googlenewsdecoder import gnewsdecoder
    ARTICLE_EXTRACTION_AVAILABLE = True
except ImportError:
    trafilatura = None
    gnewsdecoder = None
    ARTICLE_EXTRACTION_AVAILABLE = False

import torch
import torch.nn as nn
from dotenv import load_dotenv
from sklearn.preprocessing import StandardScaler

from database import DB_PATH, connect_db
from backtesting import compare_strategies
from trading_dates import prediction_dates, completed_bars, forecast_validity, calendar_for, local_date
from news_selection import COMPANIES, _company_aliases, select_news

# ── TabPFN / HuggingFace 인증 자동 로드 ──────────────────────
load_dotenv(Path(__file__).with_name(".env"))


def _load_tabpfn_token() -> bool:
    """`.env`의 TABPFN_TOKEN 설정 여부를 확인합니다."""
    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if not token:
        print("⚠️ .env에 TABPFN_TOKEN이 설정되지 않았습니다.")
        return False
    print("✅ TabPFN 토큰 환경변수 로드 완료")
    return True


def _hf_login_from_env() -> bool:
    """`.env`의 HF_TOKEN으로 Hugging Face 세션을 인증합니다."""
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        print("⚠️ .env에 HF_TOKEN이 설정되지 않았습니다.")
        return False
    try:
        from huggingface_hub import login as hf_login

        hf_login(token=hf_token, add_to_git_credential=False)
        print("✅ HuggingFace 로그인 완료")
        return True
    except Exception as e:
        print(f"⚠️ HuggingFace 로그인 실패: {e}")
        return False

_AUTH_INITIALIZED = False


def _ensure_model_auth():
    """TabPFN을 실제 사용할 때 `.env` 인증정보를 적용합니다."""
    global _AUTH_INITIALIZED
    if _AUTH_INITIALIZED:
        return
    tabpfn_ready = _load_tabpfn_token()
    huggingface_ready = _hf_login_from_env()
    # 둘 다 실패하면 다음 종목에서 다시 시도할 수 있도록 False를 유지합니다.
    _AUTH_INITIALIZED = tabpfn_ready or huggingface_ready

# TabPFN (Google PriorLabs) - 테이블형 데이터 Transformer 기반 회귀 모델
try:
    from tabpfn import TabPFNRegressor
    TABPFN_AVAILABLE = True
except ImportError:
    TABPFN_AVAILABLE = False
    print("⚠️ tabpfn 미설치 → pip install tabpfn")

warnings.filterwarnings('ignore')


def release_cuda_memory(tag: str = ""):
    """Python GC 및 PyTorch CUDA 캐시를 회수해 유휴 VRAM을 OS에 즉시 반환합니다."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
        if tag:
            allocated_mb = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved_mb = torch.cuda.memory_reserved() / (1024 ** 2)
            print(f"      🧹 CUDA VRAM 해제 ({tag}): 할당 {allocated_mb:.0f}MB / 예약 {reserved_mb:.0f}MB")



# ──────────────────────────────────────────────
# 공통 유틸: 다음 거래일 계산
# ──────────────────────────────────────────────
# ──────────────────────────────────────────────
# 1. LSTM 모델 정의
# ──────────────────────────────────────────────
class LSTMModel(nn.Module):
    """
    3-step 다중 출력 LSTM 모델.
    입력: (batch, seq_len, input_dim)
    출력: (batch, output_dim=3)  → [T+1, T+4, T+7] 예측
    """
    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_layers,
        output_dim=3,
        dropout=0.2,
    ):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(self.dropout(out[:, -1, :]))


# ──────────────────────────────────────────────
# 2. 통합 Stock AI Agent V3
# ──────────────────────────────────────────────
class StockAIAgentV3:
    """
    머신러닝 기반 주식 분석 에이전트 (V3).

    기능:
      - 주가 + 매크로(환율·SOX) 데이터 수집
      - LLM용 뉴스 제목 및 본문 수집
      - RSI 기반 백테스트
      - Sharpe Ratio / MDD 성과 지표
      - LSTM 3-step 가격 예측 (T+1, T+4, T+7)
    """

    # 기본 학습 범위와 LSTM 크기를 한곳에서 조정합니다.
    HISTORY_PERIOD = "3y"
    LSTM_SEQUENCE_LENGTH = 30
    LSTM_HIDDEN_SIZE = 48
    LSTM_NUM_LAYERS = 1
    LSTM_MAX_EPOCHS = 100
    LSTM_MC_SAMPLES = 30
    WALK_FORWARD_FOLDS = 3

    SEMICONDUCTOR_SYMBOLS = {
        "005930.KS", "000660.KS", "042700.KS",
        "NVDA", "INTC", "AMD", "TSM", "AVGO", "QCOM", "MU",
        "ASML", "TXN", "AMAT", "LRCX", "KLAC", "ARM", "MRVL",
    }
    SECTOR_BENCHMARK_MAP = {
        "Technology": ("QQQ", "QQQ 기술주"),
        "Financial Services": ("XLF", "XLF 금융"),
        "Healthcare": ("XLV", "XLV 헬스케어"),
        "Consumer Cyclical": ("XLY", "XLY 경기소비재"),
        "Consumer Defensive": ("XLP", "XLP 필수소비재"),
        "Energy": ("XLE", "XLE 에너지"),
        "Industrials": ("XLI", "XLI 산업재"),
        "Communication Services": ("XLC", "XLC 커뮤니케이션"),
        "Utilities": ("XLU", "XLU 유틸리티"),
        "Basic Materials": ("XLB", "XLB 소재"),
        "Real Estate": ("XLRE", "XLRE 리츠"),
    }

    def __init__(self):
        self.tickers = {
            "삼성전자": "005930.KS",
            # "SK하이닉스": "000660.KS",
            # "한미반도체": "042700.KS",
            "엔비디아": "NVDA",
            "인텔":    "INTC",
            # "알파벳": "GOOGL",
            # "브로드컴": "AVGO",
        }
        self.analysis_scope = "official"
        self.db_path = DB_PATH
        self._init_analysis_db()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _init_analysis_db(self):
        """웹 대시보드가 읽는 ML 분석 이력 테이블을 준비합니다."""
        with closing(connect_db(self.db_path)) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analysis_log (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp   TEXT,
                    name        TEXT,
                    symbol      TEXT,
                    last_close  REAL,
                    rsi         REAL,
                    trend       TEXT,
                    support     REAL,
                    resistance  REAL,
                    usd_krw     REAL,
                    sox         REAL,
                    sentiment   REAL,
                    sent_label  TEXT,
                    pred_low    REAL,
                    pred_high   REAL,
                    lstm_t1     REAL,
                    lstm_t4     REAL,
                    lstm_t7     REAL,
                    tabpfn_t1   REAL,
                    tabpfn_t4   REAL,
                    tabpfn_t7   REAL,
                    lstm_metrics_json   TEXT,
                    tabpfn_metrics_json TEXT,
                    risk_score  INTEGER
                )
            """)
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(analysis_log)")
            }
            # 기존 DB에도 모델별 예측과 검증 결과 컬럼을 자동으로 추가합니다.
            new_columns = {
                "data_date": "TEXT",
                "timestamp_utc": "TEXT",
                "news_sources_json": "TEXT",
                "target_t1": "TEXT",
                "target_t4": "TEXT",
                "target_t7": "TEXT",
                "t1_actual_close": "REAL",
                "t1_evaluated_at": "TEXT",
                "t4_actual_close": "REAL",
                "t4_evaluated_at": "TEXT",
                "t7_actual_close": "REAL",
                "t7_evaluated_at": "TEXT",
                "lstm_t1": "REAL",
                "lstm_t4": "REAL",
                "lstm_t7": "REAL",
                "tabpfn_t1": "REAL",
                "tabpfn_t4": "REAL",
                "tabpfn_t7": "REAL",
                "lstm_metrics_json": "TEXT",
                "tabpfn_metrics_json": "TEXT",
                "fundamentals_json": "TEXT",
                "analysis_scope": "TEXT",
                "intraday_snapshot_json": "TEXT",
                "sector_benchmark_json": "TEXT",
                "ensemble_t1": "REAL",
                "ensemble_t4": "REAL",
                "ensemble_t7": "REAL",
            }
            for column, column_type in new_columns.items():
                if column not in columns:
                    conn.execute(
                        f"ALTER TABLE analysis_log "
                        f"ADD COLUMN {column} {column_type}"
                    )

    def _save_analysis_result(self, name: str, result: dict):
        """한 번 계산한 분석 결과를 중복 계산 없이 DB에 저장합니다."""
        df = result["df"]
        rsi = float(df["RSI"].dropna().iloc[-1])
        trend = "과매수" if rsi > 70 else ("과매도" if rsi < 30 else "중립")
        predictions = [float(value) for value in result["preds"]]
        tabpfn_predictions = result.get("tabpfn_preds") or [None, None, None]
        tabpfn_predictions = [
            float(value) if value is not None else None
            for value in tabpfn_predictions
        ]
        ensemble_predictions = result.get("ensemble_preds") or [None, None, None]
        ensemble_predictions = [
            float(value) if value is not None else None
            for value in ensemble_predictions
        ]
        recent = df.tail(20)
        volatility = float(df["Close"].pct_change().std() * np.sqrt(252) * 100)
        risk_score = min(10, max(1, int(round(volatility / 5))))
        bench_col = "SECTOR_INDEX" if "SECTOR_INDEX" in df.columns else ("SOX_Index" if "SOX_Index" in df.columns else None)
        sox_value = float(df[bench_col].iloc[-1]) if bench_col else None
        analysis_scope = result.get("analysis_scope") or "official"

        saved_at = datetime.now(timezone.utc)
        values = (
            saved_at.astimezone(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S"),
            name,
            result["symbol"],
            float(df["Close"].iloc[-1]),
            rsi,
            trend,
            float(recent["Low"].min()),
            float(recent["High"].max()),
            float(df["USD_KRW"].iloc[-1]),
            sox_value,
            min(predictions),
            max(predictions),
            predictions[0],
            predictions[1],
            predictions[2],
            tabpfn_predictions[0],
            tabpfn_predictions[1],
            tabpfn_predictions[2],
            ensemble_predictions[0],
            ensemble_predictions[1],
            ensemble_predictions[2],
            json.dumps(result["lstm_metrics"], ensure_ascii=False),
            json.dumps(result.get("tabpfn_metrics"), ensure_ascii=False)
            if result.get("tabpfn_metrics") is not None else None,
            risk_score,
            result["data_date"], result["target_t1"], result["target_t4"], result["target_t7"],
            saved_at.isoformat(),
            json.dumps(result.get("news_sources", []), ensure_ascii=False),
            json.dumps(result.get("fundamentals"), ensure_ascii=False)
            if result.get("fundamentals") is not None else None,
            analysis_scope,
            json.dumps(result.get("intraday_snapshot"), ensure_ascii=False)
            if result.get("intraday_snapshot") is not None else None,
            json.dumps(result.get("sector_benchmark"), ensure_ascii=False)
            if result.get("sector_benchmark") is not None else None,
        )
        with closing(connect_db(self.db_path)) as conn, conn:
            cursor = conn.execute("""
                INSERT INTO analysis_log (
                    timestamp, name, symbol, last_close, rsi, trend,
                    support, resistance, usd_krw, sox,
                    pred_low, pred_high,
                    lstm_t1, lstm_t4, lstm_t7,
                    tabpfn_t1, tabpfn_t4, tabpfn_t7,
                    ensemble_t1, ensemble_t4, ensemble_t7,
                    lstm_metrics_json, tabpfn_metrics_json, risk_score,
                    data_date, target_t1, target_t4, target_t7, timestamp_utc, news_sources_json,
                    fundamentals_json, analysis_scope, intraday_snapshot_json, sector_benchmark_json
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
            """, values)
            result["analysis_id"] = cursor.lastrowid

    @classmethod
    def _resolve_sector_benchmark(cls, symbol: str, fundamentals: dict = None):
        """종목 섹터·산업군에 맞는 대표 거시/섹터 지수 심볼과 표시명을 반환합니다."""
        sym = str(symbol or "").upper()
        industry = str((fundamentals or {}).get("industry") or "").lower()
        sector = str((fundamentals or {}).get("sector") or "")
        if sym in cls.SEMICONDUCTOR_SYMBOLS or "semiconductor" in industry:
            return "^SOX", "SOX 반도체"
        if sector in cls.SECTOR_BENCHMARK_MAP:
            return cls.SECTOR_BENCHMARK_MAP[sector]
        return ("QQQ", "QQQ 기술주") if not sym.endswith((".KS", ".KQ")) else ("^SOX", "SOX 반도체")

    @staticmethod
    def fetch_intraday_snapshot(symbol: str, df: pd.DataFrame) -> dict:
        """장중 참고 분석용 실시간 가격·거래량·VWAP·일중 위치 스냅샷을 수집합니다."""
        prev_close = float(df["Close"].iloc[-1])
        support = float(df.tail(20)["Low"].min())
        resistance = float(df.tail(20)["High"].max())
        ma20 = float(df["Close"].tail(20).mean())
        avg_vol_20d = float(df["Volume"].tail(20).mean()) if "Volume" in df.columns else 0.0

        live_price = None
        day_open = day_high = day_low = vwap = None
        intraday_vol = 0.0
        snap_time = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S")
        try:
            ticker = yf.Ticker(symbol)
            intraday = ticker.history(period="1d", interval="5m", prepost=True, auto_adjust=True)
            if intraday is not None and not intraday.empty:
                closes = intraday["Close"].dropna()
                if not closes.empty:
                    live_price = float(closes.iloc[-1])
                    day_open = float(intraday["Open"].dropna().iloc[0]) if not intraday["Open"].dropna().empty else live_price
                    day_high = float(intraday["High"].dropna().max()) if not intraday["High"].dropna().empty else live_price
                    day_low = float(intraday["Low"].dropna().min()) if not intraday["Low"].dropna().empty else live_price
                    vols = intraday["Volume"].fillna(0.0)
                    intraday_vol = float(vols.sum())
                    if intraday_vol > 0:
                        typical = (intraday["High"] + intraday["Low"] + intraday["Close"]) / 3.0
                        vwap = float((typical * vols).sum() / intraday_vol)
                    snap_time = str(intraday.index[-1])[:19]
            if live_price is None:
                fi = ticker.fast_info
                lp = getattr(fi, "last_price", None)
                if lp is not None and np.isfinite(float(lp)) and float(lp) > 0:
                    live_price = float(lp)
        except Exception as exc:
            print(f"      ⚠️ [{symbol}] 장중 스냅샷 조회 실패: {exc}")

        if live_price is None or live_price <= 0:
            live_price = prev_close

        day_change_pct = (live_price / prev_close - 1.0) * 100.0 if prev_close > 0 else 0.0
        gap_pct = (day_open / prev_close - 1.0) * 100.0 if (day_open and prev_close > 0) else 0.0
        vwap_gap_pct = (live_price / vwap - 1.0) * 100.0 if (vwap and vwap > 0) else None
        vol_ratio = (intraday_vol / avg_vol_20d) if (avg_vol_20d > 0 and intraday_vol > 0) else None
        intraday_pos_pct = (
            (live_price - day_low) / (day_high - day_low) * 100.0
            if (day_high is not None and day_low is not None and day_high > day_low)
            else None
        )
        vs_support_pct = (live_price / support - 1.0) * 100.0 if support > 0 else None
        vs_resistance_pct = (live_price / resistance - 1.0) * 100.0 if resistance > 0 else None
        vs_ma20_pct = (live_price / ma20 - 1.0) * 100.0 if ma20 > 0 else None

        cues = []
        if vwap_gap_pct is not None:
            cues.append(f"VWAP 대비 {vwap_gap_pct:+.2f}% ({'상회·수급 우세' if vwap_gap_pct > 0.2 else '하회·매도 우세' if vwap_gap_pct < -0.2 else '균형'})")
        if vol_ratio is not None:
            cues.append(f"거래량 20일 평균 대비 {vol_ratio:.2f}배 ({'수급 집중' if vol_ratio >= 1.3 else '보통' if vol_ratio >= 0.5 else '한산'})")
        if vs_resistance_pct is not None and vs_resistance_pct >= -1.0:
            cues.append("20일 저항선 근접/돌파 시도 구간 (추격 주의·돌파 안착 확인)")
        elif vs_support_pct is not None and vs_support_pct <= 1.5:
            cues.append("20일 지지선 근접 구간 (지지 여부·이탈 리스크 점검)")
        if abs(gap_pct) >= 2.0:
            cues.append(f"시가 갭 {gap_pct:+.2f}% 발생 (장중 변동성 확대 유의)")

        return {
            "snapshot_time": snap_time,
            "prev_close": round(prev_close, 4),
            "live_price": round(live_price, 4),
            "day_open": round(day_open, 4) if day_open is not None else None,
            "day_high": round(day_high, 4) if day_high is not None else None,
            "day_low": round(day_low, 4) if day_low is not None else None,
            "day_change_pct": round(day_change_pct, 2),
            "gap_pct": round(gap_pct, 2),
            "vwap": round(vwap, 4) if vwap is not None else None,
            "vwap_gap_pct": round(vwap_gap_pct, 2) if vwap_gap_pct is not None else None,
            "intraday_volume": int(intraday_vol) if intraday_vol else 0,
            "volume_ratio_20d": round(vol_ratio, 2) if vol_ratio is not None else None,
            "intraday_pos_pct": round(intraday_pos_pct, 1) if intraday_pos_pct is not None else None,
            "vs_support_pct": round(vs_support_pct, 2) if vs_support_pct is not None else None,
            "vs_resistance_pct": round(vs_resistance_pct, 2) if vs_resistance_pct is not None else None,
            "vs_ma20_pct": round(vs_ma20_pct, 2) if vs_ma20_pct is not None else None,
            "tactical_cues": cues,
        }

    @classmethod
    def _compute_ensemble(cls, df, lstm_preds, lstm_metrics, tabpfn_preds, tabpfn_metrics):
        """OOS walk-forward 역-MAE 가중치로 LSTM·TabPFN 누수 없는 앙상블 예측과 OOS 지표를 생성합니다."""
        if not lstm_preds or not tabpfn_preds or not lstm_metrics or not tabpfn_metrics:
            return None, None
        horizons = ("T+1", "T+4", "T+7")
        weights = {}
        ens_preds = []
        ens_intervals = {}
        lstm_iv = lstm_metrics.get("prediction_intervals") or {}
        tp_iv = tabpfn_metrics.get("prediction_intervals") or {}

        for idx, h in enumerate(horizons):
            l_mae = (lstm_metrics.get("test", {}).get("by_horizon", {}).get(h) or {}).get("mae")
            t_mae = (tabpfn_metrics.get("test", {}).get("by_horizon", {}).get(h) or {}).get("mae")
            if l_mae and t_mae and l_mae > 1e-9 and t_mae > 1e-9:
                raw_w_l = (1.0 / l_mae) / ((1.0 / l_mae) + (1.0 / t_mae))
                w_l = float(np.clip(raw_w_l, 0.2, 0.8))
            else:
                w_l = 0.5
            w_t = round(1.0 - w_l, 4)
            w_l = round(w_l, 4)
            weights[h] = {"lstm": w_l, "tabpfn": w_t}
            ens_preds.append(float(w_l * lstm_preds[idx] + w_t * tabpfn_preds[idx]))

            if h in lstm_iv and h in tp_iv:
                ens_intervals[h] = {
                    "low": float(w_l * lstm_iv[h]["low"] + w_t * tp_iv[h]["low"]),
                    "mid": float(w_l * lstm_iv[h]["mid"] + w_t * tp_iv[h]["mid"]),
                    "high": float(w_l * lstm_iv[h]["high"] + w_t * tp_iv[h]["high"]),
                    "method": "oos_inverse_mae_ensemble",
                }

        # OOS T+1 앙상블은 누수 방지를 위해 공통 날짜에 대해 단순 50/50 또는 직전 fold 성과 기반(인과적)으로 계산합니다.
        l_oos = lstm_metrics.get("oos_t1_predictions") or {}
        t_oos = tabpfn_metrics.get("oos_t1_predictions") or {}
        common_dates = sorted(set(l_oos) & set(t_oos))
        ens_oos = {}
        ens_metrics = {
            "weights": weights,
            "method": "oos_inverse_mae",
            "prediction_intervals": ens_intervals or None,
        }
        if common_dates:
            # 날짜를 3개 구간으로 나눠 이전 구간까지의 실제 오차로만 다음 구간 가중치를 결정(zero lookahead)
            close_map = {str(d.date()): float(v) for d, v in df["Close"].items()}
            prev_map = {}
            date_list = [str(d.date()) for d in df.index]
            for pos in range(1, len(date_list)):
                prev_map[date_list[pos]] = close_map[date_list[pos - 1]]

            y_true, y_pred, y_naive = [], [], []
            cum_l_err, cum_t_err = [], []
            for d in common_dates:
                if cum_l_err and cum_t_err and len(cum_l_err) >= 5:
                    lm = float(np.mean(cum_l_err))
                    tm = float(np.mean(cum_t_err))
                    wl = float(np.clip((1.0 / max(lm, 1e-9)) / ((1.0 / max(lm, 1e-9)) + (1.0 / max(tm, 1e-9))), 0.2, 0.8))
                else:
                    wl = 0.5
                pred_val = wl * float(l_oos[d]) + (1.0 - wl) * float(t_oos[d])
                ens_oos[d] = float(pred_val)
                if d in close_map and d in prev_map:
                    actual = close_map[d]
                    base = prev_map[d]
                    y_true.append(actual)
                    y_pred.append(pred_val)
                    y_naive.append(base)
                    cum_l_err.append(abs(float(l_oos[d]) - actual))
                    cum_t_err.append(abs(float(t_oos[d]) - actual))

            ens_metrics["oos_t1_predictions"] = ens_oos
            if y_true:
                test_m = cls._regression_metrics(y_true, y_pred, y_naive)
                naive_m = cls._regression_metrics(y_true, y_naive, y_naive)
                comp = cls._compare_with_naive(test_m, naive_m)
                ens_metrics["test"] = {**test_m, "by_horizon": {"T+1": test_m}}
                ens_metrics["naive_baseline"] = {**naive_m, "by_horizon": {"T+1": naive_m}}
                ens_metrics["comparison"] = comp
                ens_metrics["test_samples"] = len(y_true)
                ens_metrics["meets_baseline"] = bool(comp["beats_naive"])
                ens_metrics["baseline_warning"] = None if comp["beats_naive"] else "Ensemble T+1 naive baseline 미달"

        return ens_preds, ens_metrics

    def _analyze_stock(self, name: str, symbol: str):
        """단일 종목의 모든 ML 계산을 한 번 수행하고 저장합니다."""
        scope = getattr(self, "analysis_scope", "official")
        if scope not in ("official", "intraday"):
            scope = "official"
        print(f"[STEP 1/7] [{name}] 주가·거시 데이터 수집 중... ({'장중 참고' if scope == 'intraday' else '공식 장마감'})")
        fundamentals = self.fetch_fundamentals(symbol)
        df = self.fetch_data(symbol, fundamentals=fundamentals)
        if df is None or len(df) < 30:
            print(f"⚠️ {name}: 데이터 부족, 건너뜁니다.")
            return None

        dates = prediction_dates(df.index[-1], symbol)
        if scope == "official":
            valid, reason = forecast_validity(dates['data_date'], dates['target_t1'], symbol)
            if not valid:
                raise ValueError(f'예측 학습 중단: {reason}')
        else:
            print(f"⚡ [{name}] 장중 참고 분석 모드: 확정 일봉({dates['data_date']})으로 ML 학습 + 실시간 장중 스냅샷 결합 (사후평가 제외)")

        df = self._enrich_technical_features(df)
        print(f"📅 [{name}] 최신 확정 일봉: {df.index[-1].date()} | 수집 {len(df)}거래일")
        bt_ret, equity = self.backtest(df)
        sharpe, mdd    = self.calculate_performance_metrics(equity)

        intraday_snapshot = self.fetch_intraday_snapshot(symbol, df) if scope == "intraday" else None

        print(f"[STEP 2/7] [{name}] 뉴스·기업 펀더멘털 수집 중...")
        if not fundamentals or not fundamentals.get("next_earnings_date"):
            fundamentals = self.fetch_fundamentals(symbol, reference_date=dates["data_date"])
        titles = self.get_news_titles(name, symbol=symbol)
        news_articles = self.get_financial_news_articles(name, symbol)
        news_sources = [
            {"id": f"N{i}", **{key: article.get(key, "") for key in
             ("title", "source", "published", "url", "content_type", "body")}}
            for i, article in enumerate(news_articles, 1)
        ]
        if not news_sources:
            news_sources = [{"id": f"N{i}", "title": title, "source": "미확인",
                             "published": "", "url": "", "content_type": "제목"}
                            for i, title in enumerate(titles[:3], 1)]

        print(f"[STEP 3/7] [{name}] LSTM 학습·검증 및 XAI 분석 중...")
        preds, model, last_seq, baseline_seq, lstm_metrics = self.predict_multi_step(df)
        lstm_feature_names = lstm_metrics.get("feature_names")
        lstm_xai = self.get_lstm_xai(
            model, last_seq, baseline_seq, feature_names=lstm_feature_names
        )
        if lstm_xai.get("feature_importance"):
            lstm_metrics["feature_importance"] = lstm_xai["feature_importance"]
        if lstm_xai.get("temporal_importance"):
            lstm_metrics["temporal_importance"] = lstm_xai["temporal_importance"]
        if lstm_xai.get("top_lags"):
            lstm_metrics["top_lags"] = lstm_xai["top_lags"]
        # LSTM 예측과 XAI가 끝났으므로 TabPFN 진입 전 GPU 모델·텐서를 즉시 해제합니다.
        del model, last_seq, baseline_seq
        release_cuda_memory("LSTM 완료")

        print(f"[STEP 4/7] [{name}] TabPFN 학습·검증 및 XAI 분석 중...")
        tabpfn_preds, tabpfn_metrics = self.predict_tabpfn(df)
        ensemble_preds, ensemble_metrics = self._compute_ensemble(
            df, preds, lstm_metrics, tabpfn_preds, tabpfn_metrics
        )
        if ensemble_metrics:
            lstm_metrics["ensemble_metrics"] = ensemble_metrics

        model_metrics = {"lstm": lstm_metrics}
        if tabpfn_metrics:
            model_metrics["tabpfn"] = tabpfn_metrics
        if ensemble_metrics and ensemble_metrics.get("oos_t1_predictions"):
            model_metrics["ensemble"] = ensemble_metrics
        comparison = compare_strategies(
            df, {key: value["oos_t1_predictions"] for key, value in model_metrics.items()}
        )
        higher_costs = compare_strategies(
            df, {key: value["oos_t1_predictions"] for key, value in model_metrics.items()},
            fee_bps=20, slippage_bps=10,
        )
        for key, strategy in comparison["strategies"].items():
            strategy["double_cost_return_pct"] = higher_costs["strategies"][key]["return_pct"]
        comparison["data_date"] = str(df.index[-1].date())
        # 중복 저장을 막기 위해 공통 OOS 전략 백테스트는 lstm_metrics 한 곳에만 보관합니다.
        lstm_metrics["strategy_backtest"] = comparison
        print(f"📊 OOS 전략 비교 {comparison['start']} ~ {comparison['end']} (비용 차감)")
        print("   ℹ️ T+7 정답이 필요한 공통 OOS 표본 기준: 각 fold 경계와 최근 6거래일의 일부 신호가 제외됩니다.")
        for key, value in comparison["strategies"].items():
            print(f"  {key}: 수익률 {value['return_pct']:.2f}% | Sharpe {value['sharpe']:.2f} | MDD {value['mdd_pct']:.2f}% | 주문 {value['orders']}회")

        # 장중 참고 분석 시 실시간 현재가 기준 앙상블 기대 변동폭 참고치 첨부
        if intraday_snapshot and intraday_snapshot.get("live_price"):
            ref_preds = ensemble_preds or preds
            base_c = float(df["Close"].iloc[-1])
            lp = float(intraday_snapshot["live_price"])
            if base_c > 0 and ref_preds:
                intraday_snapshot["anchored_forecast"] = {
                    f"T+{h}": {
                        "close_based_price": round(float(p), 4),
                        "expected_return_pct": round((float(p) / base_c - 1.0) * 100.0, 2),
                        "live_anchored_price": round(lp * (float(p) / base_c), 4),
                    }
                    for h, p in zip((1, 4, 7), ref_preds)
                }

        sector_benchmark = {
            "symbol": df.attrs.get("sector_benchmark_symbol", "^SOX"),
            "label": df.attrs.get("sector_benchmark_label", "SOX 반도체"),
            "value": float(df["SECTOR_INDEX"].iloc[-1]) if "SECTOR_INDEX" in df.columns else (
                float(df["SOX_Index"].iloc[-1]) if "SOX_Index" in df.columns else None
            ),
        }

        result = {
            **dates,
            "df": df,
            "symbol": symbol,
            "analysis_scope": scope,
            "intraday_snapshot": intraday_snapshot,
            "sector_benchmark": sector_benchmark,
            "bt_ret": bt_ret,
            "sharpe": sharpe,
            "mdd": mdd,
            "titles": titles,
            "news_articles": news_articles,
            "news_sources": news_sources,
            "fundamentals": fundamentals,
            "preds": preds,
            "tabpfn_preds": tabpfn_preds,
            "ensemble_preds": ensemble_preds,
            "ensemble_metrics": ensemble_metrics,
            "lstm_metrics": lstm_metrics,
            "tabpfn_metrics": tabpfn_metrics,
            "model": None,
            "l_seq": None,
            "baseline_seq": None,
        }
        if scope == "official":
            valid, reason = forecast_validity(result['data_date'], result['target_t1'], symbol)
            if not valid:
                raise ValueError(f'예측 저장 중단: {reason}')
        self._save_analysis_result(name, result)
        if scope == "official":
            try:
                from forecast_tracking import evaluate_all_horizons
                with closing(connect_db(self.db_path, row_factory=True)) as conn:
                    evaluate_all_horizons(conn, name, unique_targets=True)
            except Exception as exc:
                print(f"      ⚠️ [{name}] 이전 예측 실제 종가 자동 갱신 실패: {exc}")
        print(f"✅ [{name}] ML 분석 및 DB 저장 완료. ({scope})")
        return result

    # ── 데이터 수집 ──────────────────────────
    @staticmethod
    def _drop_incomplete_daily_bar(df: pd.DataFrame, symbol: str):
        """거래소 정규장이 끝나기 전 생성된 당일 미완성 일봉을 제거합니다."""
        return completed_bars(df, symbol)

    @staticmethod
    def _close_times_utc(index, timezone_name: str, close_time: clock_time):
        """일봉 날짜와 시장 마감 시각을 결합해 UTC 확정 시각으로 변환합니다."""
        timezone = ZoneInfo(timezone_name)
        utc = ZoneInfo("UTC")
        close_timestamps = []
        for value in index:
            timestamp = pd.Timestamp(value)
            if timestamp.tzinfo is not None:
                timestamp = timestamp.tz_convert(timezone)
            local_close = datetime.combine(
                timestamp.date(), close_time, tzinfo=timezone
            )
            close_timestamps.append(local_close.astimezone(utc))
        return pd.to_datetime(close_timestamps, utc=True)

    @staticmethod
    def _session_close_times_utc(index, symbol: str):
        """거래소 달력의 실제 정규장 마감 시각을 사용합니다."""
        if len(index) == 0:
            return pd.DatetimeIndex([], tz='UTC')
        calendar = calendar_for(symbol)
        dates = [local_date(value, calendar) for value in index]
        schedule = calendar.schedule(start_date=min(dates), end_date=max(dates))
        closes = {stamp.date(): value for stamp, value in schedule['market_close'].items()}
        return pd.to_datetime([closes.get(day, pd.NaT) for day in dates], utc=True)

    @classmethod
    def _merge_confirmed_macro(
        cls,
        stock_df: pd.DataFrame,
        macro_series: pd.Series,
        stock_symbol: str,
        macro_name: str,
    ) -> pd.Series:
        """주가 마감 전에 확정된 가장 최신 거시지표만 결합합니다."""
        macro_rules = {
            "USD_KRW": ("America/New_York", clock_time(17, 0)),
            "SOX_Index": ("America/New_York", clock_time(16, 0)),
            "SECTOR_INDEX": ("America/New_York", clock_time(16, 0)),
            "MARKET_INDEX": (
                ("Asia/Seoul", clock_time(15, 30))
                if str(stock_symbol).upper().endswith((".KS", ".KQ"))
                else ("America/New_York", clock_time(16, 0))
            ),
            "VIX": ("America/New_York", clock_time(16, 0)),
            "US10Y": ("America/New_York", clock_time(16, 0)),
        }
        macro_timezone, macro_close = macro_rules[macro_name]

        stock_times = cls._session_close_times_utc(stock_df.index, stock_symbol)
        if macro_name in ("SOX_Index", "SECTOR_INDEX", "VIX"):
            macro_times = cls._session_close_times_utc(macro_series.index, 'NVDA')
        elif macro_name == "MARKET_INDEX":
            cal_symbol = '005930.KS' if str(stock_symbol).upper().endswith((".KS", ".KQ")) else 'NVDA'
            macro_times = cls._session_close_times_utc(macro_series.index, cal_symbol)
        else:
            macro_times = cls._close_times_utc(macro_series.index, macro_timezone, macro_close)
        left = pd.DataFrame({
            "_stock_row": np.arange(len(stock_df)),
            "_confirmed_at": stock_times,
        }).sort_values("_confirmed_at")
        right = pd.DataFrame({
            "_confirmed_at": macro_times,
            macro_name: pd.to_numeric(macro_series, errors="coerce").to_numpy(),
        })
        right = (
            right.dropna(subset=['_confirmed_at', macro_name])
            .drop_duplicates("_confirmed_at", keep="last")
            .sort_values("_confirmed_at")
        )
        if right.empty:
            return pd.Series(np.nan, index=stock_df.index, name=macro_name)

        merged = pd.merge_asof(
            left,
            right,
            on="_confirmed_at",
            direction="backward",
            allow_exact_matches=True,
        )
        values = (
            merged.sort_values("_stock_row")[macro_name]
            .to_numpy(dtype=np.float64)
        )
        return pd.Series(values, index=stock_df.index, name=macro_name)

    def fetch_data(self, symbol: str, fundamentals: dict = None):
        """yfinance로 3년치 일봉 + 환율·섹터 대표 지수 + 종목 시장별 거시지표(KOSPI/S&P500·VIX·미국채10년)를 수집합니다."""
        df = yf.download(
            symbol,
            period=self.HISTORY_PERIOD,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        if df.empty:
            return None

        # MultiIndex 컬럼 처리 (최신 yfinance 대응)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = self._drop_incomplete_daily_bar(df, symbol)
        if df.empty:
            return None

        is_kr = symbol.upper().endswith((".KS", ".KQ"))
        bench_sym, bench_label = self._resolve_sector_benchmark(symbol, fundamentals)

        # 환율(필수) + 종목 섹터 맞춤 대표 지수 수집
        fx_data = yf.download(
            "KRW=X",
            period=self.HISTORY_PERIOD,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )['Close']
        if isinstance(fx_data, pd.DataFrame):
            fx_data = fx_data.iloc[:, 0]
        df["USD_KRW"] = self._merge_confirmed_macro(df, fx_data, symbol, "USD_KRW")

        try:
            sec_raw = yf.download(
                bench_sym,
                period=self.HISTORY_PERIOD,
                interval="1d",
                auto_adjust=True,
                progress=False,
            )['Close']
            if isinstance(sec_raw, pd.DataFrame):
                sec_raw = sec_raw.iloc[:, 0]
            df["SECTOR_INDEX"] = self._merge_confirmed_macro(df, sec_raw, symbol, "SECTOR_INDEX")
            if bench_sym == "^SOX":
                df["SOX_Index"] = df["SECTOR_INDEX"]
        except Exception as exc:
            print(f"      ⚠️ 섹터 지수({bench_label}/{bench_sym}) 수집 실패, ^SOX 폴백: {exc}")
            m_data = yf.download("^SOX", period=self.HISTORY_PERIOD, interval="1d", auto_adjust=True, progress=False)['Close']
            if isinstance(m_data, pd.DataFrame):
                m_data = m_data.iloc[:, 0]
            df["SOX_Index"] = self._merge_confirmed_macro(df, m_data, symbol, "SOX_Index")
            df["SECTOR_INDEX"] = df["SOX_Index"]
            bench_sym, bench_label = "^SOX", "SOX 반도체"

        # 시장 성격별 확장 매크로 병합 (실패 시 기존 핵심 피처로 계속 진행)
        optional_macros = {
            "MARKET_INDEX": "^KS11" if is_kr else "^GSPC",
            "VIX": "^VIX",
            "US10Y": "^TNX",
        }
        for col_name, m_sym in optional_macros.items():
            try:
                raw_m = yf.download(
                    m_sym,
                    period=self.HISTORY_PERIOD,
                    interval="1d",
                    auto_adjust=True,
                    progress=False,
                )
                if raw_m is None or raw_m.empty:
                    continue
                m_close = raw_m["Close"]
                if isinstance(m_close, pd.DataFrame):
                    m_close = m_close.iloc[:, 0]
                merged_series = self._merge_confirmed_macro(df, m_close, symbol, col_name)
                if merged_series.notna().sum() >= 30:
                    df[col_name] = merged_series
            except Exception as exc:
                print(f"      ⚠️ 확장 거시지표({col_name}/{m_sym}) 수집 생략: {exc}")

        # 과거 값으로만 채워 미래 데이터가 과거 행에 들어가는 누수를 막습니다.
        df = df.ffill().dropna()
        df.attrs["symbol"] = symbol
        df.attrs["market_index_label"] = "KOSPI" if is_kr else "S&P500"
        df.attrs["sector_benchmark_symbol"] = bench_sym
        df.attrs["sector_benchmark_label"] = bench_label
        return df

    @staticmethod
    def _enrich_technical_features(df: pd.DataFrame) -> pd.DataFrame:
        """누수 없는 과거 기준 기술적 지표를 DataFrame에 추가합니다."""
        out = df.copy()
        close = out["Close"].astype(float)
        out["RSI"] = ta.rsi(close, length=14)
        out["EMA20"] = ta.ema(close, length=20)
        out["EMA60"] = ta.ema(close, length=60)
        fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
        slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
        out["MACD"] = fast - slow
        out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False, min_periods=9).mean()
        out["MACD_OSC"] = out["MACD"] - out["MACD_SIGNAL"]
        out["MACD_OSC_PCT"] = out["MACD_OSC"] / close.replace(0, np.nan)
        if {"High", "Low"}.issubset(out.columns):
            high = out["High"].astype(float)
            low = out["Low"].astype(float)
            prev_close = close.shift(1)
            tr = pd.concat(
                [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
                axis=1,
            ).max(axis=1)
            atr14 = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
            out["ATR_PCT"] = atr14 / close.replace(0, np.nan)
        else:
            out["ATR_PCT"] = close.pct_change().rolling(14).std()
        return out

    @staticmethod
    def fetch_fundamentals(symbol: str, reference_date: str = None) -> dict:
        """yfinance에서 기업 펀더멘털(PER·PBR·시총·52주 위치)과 다음 실적발표일(D-Day)을 수집합니다."""
        def _safe_float(val):
            try:
                num = float(val)
                return num if np.isfinite(num) else None
            except (TypeError, ValueError):
                return None

        result = {
            "symbol": symbol,
            "sector": None,
            "industry": None,
            "market_cap": None,
            "trailing_pe": None,
            "forward_pe": None,
            "price_to_book": None,
            "dividend_yield_pct": None,
            "fifty_two_week_high": None,
            "fifty_two_week_low": None,
            "fifty_two_week_pos_pct": None,
            "analyst_target_mean": None,
            "recommendation_key": None,
            "next_earnings_date": None,
            "earnings_d_day": None,
        }
        try:
            ticker = yf.Ticker(symbol)
            info = {}
            try:
                info = ticker.info or {}
            except Exception:
                info = {}
            if isinstance(info, dict):
                result["sector"] = info.get("sector") or None
                result["industry"] = info.get("industry") or None
                result["market_cap"] = _safe_float(info.get("marketCap"))
                result["trailing_pe"] = _safe_float(info.get("trailingPE"))
                result["forward_pe"] = _safe_float(info.get("forwardPE"))
                result["price_to_book"] = _safe_float(info.get("priceToBook"))
                div = _safe_float(info.get("dividendYield"))
                if div is not None:
                    # yfinance 버전에 따라 0.025(비율) 또는 2.5(%)로 반환되므로 보정합니다.
                    result["dividend_yield_pct"] = round(div * 100.0 if div < 0.25 else div, 2)
                high52 = _safe_float(info.get("fiftyTwoWeekHigh"))
                low52 = _safe_float(info.get("fiftyTwoWeekLow"))
                cur_price = _safe_float(
                    info.get("currentPrice")
                    or info.get("regularMarketPrice")
                    or info.get("previousClose")
                )
                result["fifty_two_week_high"] = high52
                result["fifty_two_week_low"] = low52
                if high52 is not None and low52 is not None and cur_price is not None and high52 > low52:
                    result["fifty_two_week_pos_pct"] = round(
                        (cur_price - low52) / (high52 - low52) * 100.0, 1
                    )
                result["analyst_target_mean"] = _safe_float(info.get("targetMeanPrice"))
                rec = info.get("recommendationKey")
                result["recommendation_key"] = str(rec) if rec else None

            # 다음 실적발표일(Earnings Date) 추출
            next_date = None
            try:
                cal = ticker.calendar
                raw_dates = []
                if isinstance(cal, dict):
                    ed = cal.get("Earnings Date")
                    raw_dates = ed if isinstance(ed, (list, tuple)) else ([ed] if ed else [])
                elif isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
                    raw_dates = list(cal.loc["Earnings Date"].values)
                ref_dt = (
                    datetime.strptime(reference_date, "%Y-%m-%d").date()
                    if reference_date
                    else datetime.now(ZoneInfo("Asia/Seoul")).date()
                )
                parsed_dates = []
                for item in raw_dates:
                    if item is None:
                        continue
                    try:
                        d = pd.Timestamp(item).date()
                        parsed_dates.append(d)
                    except Exception:
                        continue
                upcoming = sorted(d for d in parsed_dates if (d - ref_dt).days >= -3)
                if upcoming:
                    next_date = upcoming[0]
                    result["next_earnings_date"] = next_date.isoformat()
                    result["earnings_d_day"] = int((next_date - ref_dt).days)
            except Exception:
                pass
        except Exception as exc:
            print(f"      ⚠️ [{symbol}] 펀더멘털/실적일 수집 실패: {exc}")
        return result

    # ── 뉴스 제목 수집 ────────────────────────
    @staticmethod
    def _fetch_rss_entries(query: str, korean: bool = False):
        """Google News RSS 검색 결과를 가져옵니다."""
        encoded_query = urllib.parse.quote(query)
        locale = "hl=ko&gl=KR&ceid=KR:ko" if korean else "hl=en-US&gl=US&ceid=US:en"
        url = f"https://news.google.com/rss/search?q={encoded_query}&{locale}"
        return feedparser.parse(url).entries

    @staticmethod
    def _clean_rss_summary(entry) -> str:
        """RSS summary HTML에서 태그와 제목 중복 문구를 제거한 요약 텍스트를 추출합니다."""
        raw_summary = getattr(entry, "summary", None) or (
            entry.get("summary", "") if isinstance(entry, dict) else ""
        )
        raw_title = getattr(entry, "title", None) or (
            entry.get("title", "") if isinstance(entry, dict) else ""
        )
        if not raw_summary:
            return ""
        cleaned = " ".join(unescape(re.sub(r"<[^>]+>", " ", str(raw_summary))).split())
        title_clean = " ".join(unescape(str(raw_title)).split())
        if not cleaned or cleaned.casefold() == title_clean.casefold():
            return ""
        if title_clean and cleaned.startswith(title_clean):
            remainder = cleaned[len(title_clean):].lstrip(" -–—:·|")
            if len(remainder) >= 25:
                return remainder
            return ""
        return cleaned if len(cleaned) >= 25 else ""

    def get_news_titles(self, name: str, symbol: str = None):
        """기사 본문을 얻지 못했을 때 LLM에 전달할 뉴스 제목을 수집합니다."""
        is_korean = bool(symbol and symbol.upper().endswith((".KS", ".KQ")))
        company = name if is_korean else _company_aliases(name, symbol)[0]
        entries = self._fetch_rss_entries(f"{company} when:14d", korean=is_korean)
        selected = select_news(entries, name, limit=3, symbol=symbol)
        if not selected and is_korean:
            en_query = _company_aliases(name, symbol)[0]
            entries = self._fetch_rss_entries(f"{en_query} when:14d", korean=False)
            selected = select_news(entries, name, limit=3, symbol=symbol)
        return [entry.title for entry, _, _ in selected]

    def _extract_article_record(self, entry, display_source, relevance_score, reasons):
        """단일 RSS 엔트리에서 본문·요약과 메타데이터를 추출합니다."""
        article_url = entry.link
        body = ""
        content_type = "제목"
        if ARTICLE_EXTRACTION_AVAILABLE:
            try:
                decoded = gnewsdecoder(entry.link, interval=0.2)
                if decoded.get("status"):
                    article_url = decoded["decoded_url"]
                    downloaded = trafilatura.fetch_url(article_url)
                    if downloaded:
                        body = trafilatura.extract(
                            downloaded,
                            include_comments=False,
                            include_tables=False,
                        ) or ""
                        if len(body) >= 200:
                            content_type = "본문"
                        else:
                            metadata = trafilatura.extract_metadata(downloaded)
                            description = metadata.description if metadata else ""
                            if description:
                                body = description
                                content_type = "기사 요약"
                            else:
                                body = ""
            except Exception as exc:
                print(f"      ⚠️ {display_source} 본문 수집 실패: {exc}")

        if not body:
            rss_summary = self._clean_rss_summary(entry)
            if rss_summary:
                body = rss_summary
                content_type = "기사 요약"

        body = " ".join(body.split())[:2500]
        return {
            "source": display_source,
            "selection_reason": reasons,
            "relevance_score": relevance_score,
            "title": entry.title,
            "published": getattr(entry, "published", ""),
            "url": article_url,
            "body": body,
            "content_type": content_type,
        }

    def get_financial_news_articles(self, name: str, symbol: str):
        """지정 금융 언론사별 최근 14일의 주가 관련 기사를 선별해 본문을 수집합니다."""
        is_kr_stock = symbol.upper().endswith((".KS", ".KQ"))
        articles = []
        if is_kr_stock:
            # 삼성전자 포함 국내 상장 종목은 한국어 Google News RSS에서 국내 기사를 우선 수집합니다.
            kr_limit = 2 if name in COMPANIES else 4
            entries = self._fetch_rss_entries(f"{name} 주가 OR 실적 OR 공시 when:14d", korean=True)
            selected = select_news(entries, name, limit=kr_limit, symbol=symbol)
            for entry, relevance_score, reasons in selected:
                source_title = entry.get("source", {}).get("title", "국내 언론")
                print(f"      📰 {source_title}: {entry.title} (선정: {', '.join(reasons)})")
                articles.append(
                    self._extract_article_record(entry, source_title, relevance_score, reasons)
                )
            if name not in COMPANIES:
                return articles

        sources = {
            "Bloomberg": ("Bloomberg",),
            "Wall Street Journal": ("WSJ", "The Wall Street Journal", "Wall Street Journal"),
            "Financial Times": ("Financial Times",),
            "Reuters": ("Reuters",),
            "CNBC": ("CNBC",),
            "Yahoo Finance": ("Yahoo Finance",),
        }
        company_query = _company_aliases(name, symbol)[0]
        en_limit = 2 if is_kr_stock else len(sources)
        added_en = 0

        for display_source, accepted_names in sources.items():
            if added_en >= en_limit:
                break
            source_query = accepted_names[0]
            entries = self._fetch_rss_entries(
                f'{company_query} source:"{source_query}" when:14d'
            )
            selected = select_news(entries, name, accepted_names, symbol=symbol)
            if not selected:
                continue
            entry, relevance_score, reasons = selected[0]
            print(f"      📰 {display_source}: {entry.title} (선정: {', '.join(reasons)})")
            articles.append(
                self._extract_article_record(entry, display_source, relevance_score, reasons)
            )
            added_en += 1

        # 비반도체·검색 종목 등에서 Google News 기사가 부족할 때 yfinance 내장 뉴스를 보조 소스로 활용합니다.
        if len(articles) < 2:
            try:
                yf_news = yf.Ticker(symbol).news or []
                seen_titles = {re.sub(r"\W+", "", a.get("title", "").lower()) for a in articles}
                for item in yf_news:
                    if len(articles) >= 4:
                        break
                    content = item.get("content") if isinstance(item.get("content"), dict) else item
                    title = str(content.get("title") or "").strip()
                    if not title:
                        continue
                    norm_key = re.sub(r"\W+", "", title.lower())
                    if norm_key in seen_titles:
                        continue
                    summary = str(content.get("summary") or content.get("description") or "").strip()
                    pub = str(content.get("pubDate") or "")
                    if not pub and item.get("providerPublishTime"):
                        try:
                            pub = datetime.fromtimestamp(
                                float(item["providerPublishTime"]), tz=timezone.utc
                            ).strftime("%a, %d %b %Y %H:%M:%S GMT")
                        except Exception:
                            pub = ""
                    provider = content.get("provider")
                    source_name = (
                        provider.get("displayName") if isinstance(provider, dict)
                        else str(item.get("publisher") or "Yahoo Finance")
                    ) or "Yahoo Finance"
                    canon = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
                    url = (
                        canon.get("url") if isinstance(canon, dict)
                        else str(item.get("link") or "")
                    )
                    seen_titles.add(norm_key)
                    articles.append({
                        "source": source_name,
                        "selection_reason": ["yfinance 보조 뉴스"],
                        "relevance_score": 1,
                        "title": title,
                        "published": pub,
                        "url": url,
                        "body": " ".join(summary.split())[:2500] if len(summary) >= 25 else "",
                        "content_type": "기사 요약" if len(summary) >= 25 else "제목",
                    })
            except Exception as exc:
                print(f"      ⚠️ yfinance 보조 뉴스 수집 생략: {exc}")

        return articles

    # ── 성과 지표 ─────────────────────────────────────────────────
    def calculate_performance_metrics(self, equity: pd.Series):
        """
        전략 잔고 곡선(equity)의 일간 수익률로
        Sharpe Ratio 와 MDD(최대 낙폭)를 계산합니다.

        equity: backtest()가 반환한 날짜별 잔고 금액 Series
        """
        returns = equity.pct_change().dropna()
        if len(returns) == 0:
            return 0.0, 0.0
        sharpe = (
            np.sqrt(252) * (returns.mean() - (0.03 / 252)) / returns.std()
            if returns.std() != 0 else 0.0
        )
        # 잔고 곡선에서 직접 drawdown 계산 (첫날 고점 누락 방지)
        running_max = equity.cummax()
        mdd         = ((equity - running_max) / running_max).min() * 100
        return float(sharpe), float(mdd)

    # ── 백테스트 ─────────────────────────────────────────────────
    def backtest(self, df: pd.DataFrame):
        """
        RSI 기반 단순 전략의 과거 수익률과 일일 잔고 곡선을 반환합니다.

        체결 규칙:
            전날 RSI 신호로 다음날 종가에 체결 (lookahead bias 방지).
            i=0 은 신호 전날이므로 체결 없이 잔고만 기록합니다.

        반환 값:
            bt_ret (float)    : 전략 총수익률 (%)
            equity (pd.Series): 날짜별 잔고 금액 — Sharpe · MDD 계산에 사용
        """
        df = df.copy()
        if 'RSI' not in df.columns:
            df['RSI'] = ta.rsi(df['Close'], length=14)
        df = df.dropna(subset=['RSI'])

        init_bal = bal = 10_000_000
        pos = 0
        equity_vals = []   # 날짜별 잔고 = 현금 + 보유 주식 평가액

        for i in range(len(df)):
            p = float(df['Close'].iloc[i])
            # 전날 RSI 신호로 오늘 종가에 체결 (i=0 은 이전 신호가 없으므로 건너뜀)
            if i > 0:
                prev_r = float(df['RSI'].iloc[i - 1])
                if prev_r < 35 and pos == 0:
                    pos = bal // p
                    bal -= pos * p
                elif prev_r > 65 and pos > 0:
                    bal += pos * p
                    pos = 0
            equity_vals.append(bal + pos * p)

        equity = pd.Series(equity_vals, index=df.index, name="equity")
        bt_ret = ((equity.iloc[-1] - init_bal) / init_bal) * 100
        return bt_ret, equity

    # ── 모델 검증 공통 함수 ────────────────────
    @staticmethod
    def _regression_metrics(y_true, y_pred, reference_values=None):
        """가격 오차와 기준 가격 대비 상승·하락 방향 정확도를 계산합니다."""
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        reference = None
        if reference_values is not None:
            reference = np.asarray(reference_values, dtype=np.float64)
            if reference.ndim == 1 and y_true.ndim == 2:
                reference = np.repeat(reference[:, None], y_true.shape[1], axis=1)
            reference = np.broadcast_to(reference, y_true.shape)

        def calculate(actual, predicted, base=None):
            error = predicted - actual
            safe_actual = np.where(np.abs(actual) < 1e-8, 1e-8, np.abs(actual))
            result = {
                "mae": float(np.mean(np.abs(error))),
                "rmse": float(np.sqrt(np.mean(error ** 2))),
                "mape": float(np.mean(np.abs(error) / safe_actual) * 100),
            }
            if base is not None:
                actual_direction = np.sign(actual - base)
                predicted_direction = np.sign(predicted - base)
                result["direction_accuracy"] = float(
                    np.mean(actual_direction == predicted_direction) * 100
                )
            return result

        result = calculate(y_true, y_pred, reference)
        if y_true.ndim == 2 and y_true.shape[1] == 3:
            # 각 예측 시점의 성능도 따로 확인할 수 있게 보관합니다.
            result["by_horizon"] = {
                label: calculate(
                    y_true[:, index],
                    y_pred[:, index],
                    reference[:, index] if reference is not None else None,
                )
                for index, label in enumerate(("T+1", "T+4", "T+7"))
            }
        return result

    @staticmethod
    def _walk_forward_boundaries(total_rows: int, fold_count: int = 3):
        """앞 70%를 시작 학습 구간으로 두고 이후 기간을 순서대로 나눕니다."""
        initial_train_end = int(total_rows * 0.70)
        boundaries = np.linspace(
            initial_train_end, total_rows, fold_count + 1, dtype=int
        )
        folds = [
            (int(boundaries[index]), int(boundaries[index + 1]))
            for index in range(fold_count)
            if boundaries[index + 1] > boundaries[index]
        ]
        if len(folds) != fold_count:
            raise ValueError("walk-forward fold를 만들기에 데이터가 부족합니다.")
        return folds

    @staticmethod
    def _compare_with_naive(model_metrics: dict, naive_metrics: dict):
        """모델 오차가 직전 종가 유지 기준보다 얼마나 개선됐는지 비교합니다."""
        def compare(model_result, naive_result):
            naive_mae = naive_result["mae"]
            improvement = (
                (naive_mae - model_result["mae"]) / naive_mae * 100
                if naive_mae > 1e-8 else 0.0
            )
            return {
                "beats_naive": model_result["mae"] < naive_mae,
                "mae_improvement_pct": float(improvement),
            }

        result = compare(model_metrics, naive_metrics)
        if "by_horizon" in model_metrics and "by_horizon" in naive_metrics:
            result["by_horizon"] = {
                horizon: compare(
                    model_metrics["by_horizon"][horizon],
                    naive_metrics["by_horizon"][horizon],
                )
                for horizon in ("T+1", "T+4", "T+7")
            }
        return result

    @staticmethod
    def _summarize_fold_metrics(fold_results: list):
        """fold별 성능의 평균과 표준편차를 모델·naive 기준별로 요약합니다."""
        metric_names = ("mae", "rmse", "mape", "direction_accuracy")

        def summarize(section_name):
            summary = {}
            for metric in metric_names:
                values = [
                    fold[section_name][metric]
                    for fold in fold_results
                    if metric in fold[section_name]
                ]
                if values:
                    summary[metric] = {
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values)),
                    }

            summary["by_horizon"] = {}
            for horizon in ("T+1", "T+4", "T+7"):
                summary["by_horizon"][horizon] = {}
                for metric in metric_names:
                    values = [
                        fold[section_name]["by_horizon"][horizon][metric]
                        for fold in fold_results
                        if metric in fold[section_name]["by_horizon"][horizon]
                    ]
                    if values:
                        summary["by_horizon"][horizon][metric] = {
                            "mean": float(np.mean(values)),
                            "std": float(np.std(values)),
                        }
            return summary

        return {
            "model": summarize("test"),
            "naive_baseline": summarize("naive_baseline"),
        }

    @staticmethod
    def _baseline_warning(metrics: dict, model_name: str):
        """전체 또는 개별 fold가 naive MAE를 넘지 못하면 경고를 반환합니다."""
        failed_sections = []
        if not metrics["comparison"]["beats_naive"]:
            failed_sections.append("전체")
        failed_sections.extend(
            f"fold {fold['fold']}"
            for fold in metrics["folds"]
            if not fold["comparison"]["beats_naive"]
        )
        if not failed_sections:
            return None
        return (
            f"{model_name} naive baseline 미달: "
            + ", ".join(failed_sections)
        )

    @staticmethod
    def _horizon_targets(values, target_first: int) -> list:
        """기준 시점으로부터 T+1, T+4, T+7 세 시점의 타겟 값을 추출합니다."""
        array = values[:, 0] if getattr(values, "ndim", 1) == 2 else values
        return [float(array[target_first + offset]) for offset in (0, 3, 6)]

    @staticmethod
    def _horizon_returns(prices, base_index: int, target_first: int) -> list:
        """기준 시점 종가(base_index) 대비 T+1, T+4, T+7 누적 수익률을 추출합니다."""
        base = max(float(prices[base_index]), 1e-8)
        return [float(prices[target_first + offset]) / base - 1.0 for offset in (0, 3, 6)]

    @staticmethod
    def _returns_to_prices(base_prices, predicted_returns) -> np.ndarray:
        """예측 수익률 배열을 기준 종가(base_prices) 기반 예측 주가로 환산합니다."""
        base = np.asarray(base_prices, dtype=np.float64)
        returns = np.asarray(predicted_returns, dtype=np.float64)
        if base.ndim == 1 and returns.ndim == 2:
            base = base[:, None]
        return base * (1.0 + returns)

    @staticmethod
    def _normalize_sequence_windows(data: np.ndarray, seq_len: int) -> np.ndarray:
        """시퀀스 내 각 피처를 윈도우 마지막 시점(seq_len-1) 대비 상대 변화율로 변환합니다."""
        windows = np.lib.stride_tricks.sliding_window_view(
            data, window_shape=seq_len, axis=0
        ).transpose(0, 2, 1)
        anchors = np.where(
            np.abs(windows[:, -1:, :]) < 1e-8, 1e-8, windows[:, -1:, :]
        )
        return ((windows / anchors) - 1.0).astype(np.float32)

    def _to_tensor(self, array) -> torch.Tensor:
        """numpy 배열 리스트를 학습 디바이스의 float32 텐서로 변환합니다."""
        return torch.tensor(
            np.asarray(array), dtype=torch.float32, device=self.device
        )

    def _build_fold_result(
        self,
        fold_number: int,
        test_start: int,
        test_end: int,
        test_true,
        test_pred,
        naive_pred,
        samples: dict,
        best_epoch: int = None,
        val_true=None,
        val_pred=None,
    ) -> dict:
        """단일 walk-forward fold의 성능 평가 결과를 딕셔너리로 구성합니다."""
        model_metrics = self._regression_metrics(test_true, test_pred, naive_pred)
        naive_metrics = self._regression_metrics(test_true, naive_pred, naive_pred)
        fold_info = {
            "fold": fold_number,
            "train_end": test_start,
            "test_range": [test_start, test_end],
        }
        if best_epoch is not None:
            fold_info["best_epoch"] = best_epoch
        if val_true is not None and val_pred is not None:
            fold_info["validation"] = self._regression_metrics(val_true, val_pred)
        fold_info.update({
            "test": model_metrics,
            "naive_baseline": naive_metrics,
            "comparison": self._compare_with_naive(model_metrics, naive_metrics),
            "samples": samples,
        })
        return fold_info

    def _build_walk_forward_metrics(
        self,
        model_name: str,
        fold_results: list,
        all_test_true: list,
        all_test_pred: list,
        all_naive_pred: list,
        oos_predictions: dict,
        all_val_true: list = None,
        all_val_pred: list = None,
        best_epoch: int = None,
    ) -> dict:
        """전체 walk-forward fold의 예측을 합쳐 종합 검증 지표를 생성합니다."""
        test_true_all = np.concatenate(all_test_true)
        test_pred_all = np.concatenate(all_test_pred)
        naive_pred_all = np.concatenate(all_naive_pred)
        test_metrics = self._regression_metrics(
            test_true_all, test_pred_all, naive_pred_all
        )
        naive_metrics = self._regression_metrics(
            test_true_all, naive_pred_all, naive_pred_all
        )
        metrics = {
            "walk_forward_folds": self.WALK_FORWARD_FOLDS,
            "folds": fold_results,
        }
        if all_val_true and all_val_pred:
            metrics["validation"] = self._regression_metrics(
                np.concatenate(all_val_true), np.concatenate(all_val_pred)
            )
        metrics.update({
            "test": test_metrics,
            "naive_baseline": naive_metrics,
            "test_samples": len(test_true_all),
            "comparison": self._compare_with_naive(test_metrics, naive_metrics),
            "fold_summary": self._summarize_fold_metrics(fold_results),
        })
        if best_epoch is not None:
            metrics["best_epoch"] = best_epoch
        metrics["oos_t1_predictions"] = oos_predictions
        metrics["baseline_warning"] = self._baseline_warning(metrics, model_name)
        metrics["meets_baseline"] = metrics["baseline_warning"] is None
        return metrics

    # 최대 100 epoch 안에서 검증 손실이 개선되지 않으면 조기 종료합니다.
    def _train_lstm(
        self, X_train, y_train, X_val=None, y_val=None, max_epochs=None, seed: int = 42
    ):
        """LSTM을 학습하고 검증 손실이 개선되지 않으면 일찍 종료합니다."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        max_epochs = max_epochs or self.LSTM_MAX_EPOCHS
        # ── 직접 조정하기 쉬운 LSTM 학습 설정 ──
        learning_rate = 0.003  # 수익률 스케일에서 안정적으로 수렴하도록 학습률 조정
        batch_size = 16        # 배치 크기: 작을수록 세밀하지만 학습 시간이 늘어납니다.
        dropout_rate = 0.2     # 과적합 조절: 과적합이 크면 값을 조금 높입니다.
        huber_delta = 1.0      # 이상치 민감도: 작을수록 급등락의 영향을 덜 받습니다.
        gradient_clip = 1.0    # 기울기 제한: 학습 중 값이 폭주하는 것을 막습니다.
        patience = 12          # 조기 종료: 검증 손실 개선을 기다리는 epoch 수입니다.

        model = LSTMModel(
            input_dim=X_train.size(-1),
            hidden_dim=self.LSTM_HIDDEN_SIZE,
            num_layers=self.LSTM_NUM_LAYERS,
            output_dim=3,
            dropout=dropout_rate,
        ).to(self.device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=1e-4
        )
        # Huber 손실은 급등락 같은 이상치가 학습을 과도하게 흔드는 것을 줄입니다.
        criterion = nn.HuberLoss(delta=huber_delta)
        best_state = None
        best_loss = float("inf")
        best_epoch = max_epochs
        wait = 0

        for epoch in range(max_epochs):
            model.train()
            indices = torch.randperm(X_train.size(0), device=X_train.device)
            for start in range(0, X_train.size(0), batch_size):
                batch_indices = indices[start:start + batch_size]
                batch_X = X_train[batch_indices]
                batch_y = y_train[batch_indices]

                optimizer.zero_grad()
                loss = criterion(model(batch_X), batch_y)
                loss.backward()
                # LSTM의 기울기가 갑자기 커지는 현상을 제한합니다.
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=gradient_clip
                )
                optimizer.step()

            # 검증 데이터가 있을 때만 조기 종료 여부를 확인합니다.
            if X_val is None:
                continue
            model.eval()
            with torch.no_grad():
                val_loss = float(criterion(model(X_val), y_val).item())
            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_epoch = epoch + 1
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        return model, best_epoch

    @staticmethod
    def _normalize_typed_sequence_windows(
        data: np.ndarray, seq_len: int, norm_types: list
    ) -> np.ndarray:
        """피처 성격별 스케일 불변 윈도우 정규화를 적용합니다."""
        windows = np.lib.stride_tricks.sliding_window_view(
            data, window_shape=seq_len, axis=0
        ).transpose(0, 2, 1).astype(np.float64, copy=True)
        for col_idx, norm_type in enumerate(norm_types):
            col = windows[:, :, col_idx]
            if norm_type == "anchor_rel":
                anchor = np.where(np.abs(col[:, -1:]) < 1e-8, 1e-8, col[:, -1:])
                windows[:, :, col_idx] = (col / anchor) - 1.0
            elif norm_type == "mean_rel":
                mean_abs = np.mean(np.abs(col), axis=1, keepdims=True)
                mean_abs = np.where(mean_abs < 1e-8, 1e-8, mean_abs)
                windows[:, :, col_idx] = np.clip((col / mean_abs) - 1.0, -5.0, 5.0)
            elif norm_type == "rsi":
                windows[:, :, col_idx] = (col - 50.0) / 100.0
            elif norm_type == "raw_scale":
                windows[:, :, col_idx] = np.clip(col, -1.0, 1.0)
        return windows.astype(np.float32)

    @classmethod
    def _lstm_feature_specs(cls, df: pd.DataFrame):
        """종목 데이터에서 LSTM 입력 피처 컬럼·정규화 유형·표시 이름을 구성합니다."""
        work = df.copy()
        if "RSI" not in work.columns or "ATR_PCT" not in work.columns or "MACD_OSC_PCT" not in work.columns:
            work = cls._enrich_technical_features(work)
        mkt_label = df.attrs.get("market_index_label") or (
            "KOSPI" if str(df.attrs.get("symbol", "")).upper().endswith((".KS", ".KQ")) else "S&P500"
        )
        sec_col = "SECTOR_INDEX" if "SECTOR_INDEX" in work.columns else "SOX_Index"
        sec_label = df.attrs.get("sector_benchmark_label") or "SOX Index"
        candidates = [
            ("Close", "anchor_rel", "Price"),
            ("USD_KRW", "anchor_rel", "USD_KRW"),
            (sec_col, "anchor_rel", sec_label),
            ("MARKET_INDEX", "anchor_rel", mkt_label),
            ("VIX", "anchor_rel", "VIX"),
            ("Volume", "mean_rel", "Volume"),
            ("RSI", "rsi", "RSI"),
            ("ATR_PCT", "raw_scale", "Volatility(ATR)"),
            ("MACD_OSC_PCT", "raw_scale", "MACD"),
        ]
        cols, norm_types, names = [], [], []
        for col, ntype, label in candidates:
            if col not in work.columns:
                continue
            series = pd.to_numeric(work[col], errors="coerce")
            # 거래량이 전부 0인 지수/종목이나 유효 표본이 부족한 선택 컬럼은 제외합니다.
            if col != "Close" and (series.notna().sum() < max(60, int(len(work) * 0.7)) or (series.abs().sum() < 1e-8)):
                continue
            work[col] = series
            cols.append(col)
            norm_types.append(ntype)
            names.append(label)
        cleaned = work[cols].replace([np.inf, -np.inf], np.nan).dropna()
        return cleaned, cols, norm_types, names

    @staticmethod
    def _build_lstm_dataset(data: np.ndarray, seq_len: int, norm_types: list = None):
        """전체 시계열에서 윈도우별 상대 변화율 입력과 기준가 대비 미래 수익률 타겟을 구성합니다."""
        if norm_types is None:
            all_windows = StockAIAgentV3._normalize_sequence_windows(data, seq_len)
        else:
            all_windows = StockAIAgentV3._normalize_typed_sequence_windows(data, seq_len, norm_types)
        close_prices = data[:, 0].astype(np.float64)
        sample_count = len(data) - seq_len - 6
        if sample_count <= 0:
            raise ValueError("LSTM 시퀀스를 구성하기에 데이터가 부족합니다.")

        X_windows = all_windows[:sample_count]
        target_first = np.arange(seq_len, seq_len + sample_count)
        target_last = target_first + 6
        base_closes = close_prices[target_first - 1]
        y_prices = np.column_stack([
            close_prices[target_first + offset] for offset in (0, 3, 6)
        ])
        safe_base = np.where(np.abs(base_closes) < 1e-8, 1e-8, base_closes)[:, None]
        y_returns = ((y_prices / safe_base) - 1.0).astype(np.float32)
        naive_prices = np.repeat(base_closes[:, None], 3, axis=1)
        return {
            "X_windows": X_windows,
            "y_returns": y_returns,
            "y_prices": y_prices,
            "naive_prices": naive_prices,
            "base_closes": base_closes,
            "target_first": target_first,
            "target_last": target_last,
            "latest_window": all_windows[-1],
        }

    def _fit_and_predict_lstm_split(
        self,
        X_windows: np.ndarray,
        y_returns: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray = None,
        eval_windows: np.ndarray = None,
        max_epochs: int = None,
        seed: int = 42,
        return_target_scaler: bool = False,
    ):
        """학습 구간 기준으로만 피처와 수익률 타겟을 표준화해 LSTM을 학습하고 예측 수익률을 복원합니다."""
        n_feat = X_windows.shape[-1]
        feat_scaler = StandardScaler()
        feat_scaler.fit(X_windows[train_idx].reshape(-1, n_feat))
        scale_X = lambda arr: feat_scaler.transform(
            arr.reshape(-1, n_feat)
        ).reshape(arr.shape).astype(np.float32)

        target_scaler = StandardScaler()
        y_train_scaled = target_scaler.fit_transform(y_returns[train_idx]).astype(np.float32)

        X_train_t = self._to_tensor(scale_X(X_windows[train_idx]))
        y_train_t = self._to_tensor(y_train_scaled)
        X_val_t, y_val_t = None, None
        if val_idx is not None and len(val_idx):
            X_val_t = self._to_tensor(scale_X(X_windows[val_idx]))
            y_val_t = self._to_tensor(
                target_scaler.transform(y_returns[val_idx]).astype(np.float32)
            )

        model, best_epoch = self._train_lstm(
            X_train_t, y_train_t, X_val_t, y_val_t, max_epochs=max_epochs, seed=seed
        )
        pred_returns = None
        eval_tensor = None
        if eval_windows is not None:
            eval_tensor = self._to_tensor(scale_X(eval_windows))
            model.eval()
            with torch.no_grad():
                pred_scaled = model(eval_tensor).cpu().numpy()
            pred_returns = target_scaler.inverse_transform(pred_scaled)
        if return_target_scaler:
            return model, best_epoch, pred_returns, X_train_t, eval_tensor, target_scaler
        return model, best_epoch, pred_returns, X_train_t, eval_tensor

    @classmethod
    def _predict_lstm_mc_dropout(
        cls,
        model: nn.Module,
        eval_tensor: torch.Tensor,
        target_scaler: StandardScaler,
        last_close: float,
        n_samples: int = 30,
        seed: int = 777,
    ) -> dict:
        """추론 시 Dropout만 활성화해 MC Dropout 기반 T+1/T+4/T+7 10%~90% 예측 구간을 산출합니다."""
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model.eval()
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.train()
        samples_scaled = []
        try:
            with torch.no_grad():
                for _ in range(max(5, int(n_samples))):
                    samples_scaled.append(model(eval_tensor).cpu().numpy()[0])
        finally:
            model.eval()
        arr_scaled = np.asarray(samples_scaled, dtype=np.float64)
        arr_returns = target_scaler.inverse_transform(arr_scaled)
        arr_prices = cls._returns_to_prices(last_close, arr_returns)
        intervals = {}
        for idx, horizon in enumerate(("T+1", "T+4", "T+7")):
            col = arr_prices[:, idx]
            p10, p50, p90 = np.percentile(col, [10, 50, 90])
            intervals[horizon] = {
                "low": float(p10),
                "mid": float(p50),
                "high": float(p90),
                "std": float(np.std(col)),
                "method": "mc_dropout",
                "samples": int(len(col)),
            }
        return intervals

    # ── LSTM 예측 ─────────────────────────────
    def predict_multi_step(self, df: pd.DataFrame):
        """
        시간순 3-fold walk-forward로 LSTM의 T+1, T+4, T+7을 검증합니다.
        종목 시장·기술지표 확장 피처의 스케일 불변 윈도우와 누적 수익률 타겟을 학습하고,
        최종 예측 시 MC Dropout으로 10%~90% 신뢰구간을 함께 산출합니다.
        """
        feat_df, _, norm_types, feature_names = self._lstm_feature_specs(df)
        data = feat_df.to_numpy(dtype=np.float32)
        seq_len = self.LSTM_SEQUENCE_LENGTH
        dataset = self._build_lstm_dataset(data, seq_len, norm_types=norm_types)
        X_windows = dataset["X_windows"]
        y_returns = dataset["y_returns"]
        y_prices = dataset["y_prices"]
        naive_prices = dataset["naive_prices"]
        base_closes = dataset["base_closes"]
        target_first = dataset["target_first"]
        target_last = dataset["target_last"]

        fold_boundaries = self._walk_forward_boundaries(
            len(data), self.WALK_FORWARD_FOLDS
        )
        fold_results = []
        best_epochs = []
        oos_predictions = {}
        all_val_true, all_val_pred = [], []
        all_test_true, all_test_pred, all_naive_pred = [], [], []
        min_retrain_epochs = 5

        for fold_number, (test_start, test_end) in enumerate(fold_boundaries, 1):
            # 각 fold 학습 구간의 마지막 15%는 조기 종료 검증에만 사용합니다.
            val_start = int(test_start * 0.85)
            if val_start <= seq_len + 7 or test_end - test_start < 8:
                raise ValueError("LSTM walk-forward 분리에 필요한 데이터가 부족합니다.")

            train_idx = np.flatnonzero(target_last < val_start)
            val_idx = np.flatnonzero(
                (target_first >= val_start) & (target_last < test_start)
            )
            full_train_idx = np.flatnonzero(target_last < test_start)
            test_idx = np.flatnonzero(
                (target_first >= test_start) & (target_last < test_end)
            )
            if any(len(idx) == 0 for idx in (train_idx, val_idx, full_train_idx, test_idx)):
                raise ValueError(
                    f"LSTM walk-forward fold {fold_number}에 빈 구간이 있습니다."
                )

            _, fold_best_epoch, val_pred_returns, _, _ = self._fit_and_predict_lstm_split(
                X_windows,
                y_returns,
                train_idx=train_idx,
                val_idx=val_idx,
                eval_windows=X_windows[val_idx],
                seed=42 + fold_number,
            )
            best_epochs.append(fold_best_epoch)
            val_true = y_prices[val_idx]
            val_pred = self._returns_to_prices(base_closes[val_idx], val_pred_returns)

            # 전체 fold 학습 구간(85% -> 100%) 재학습 시 최소 epoch 하한과 독립 시드를 보장합니다.
            retrain_epochs = max(min_retrain_epochs, fold_best_epoch)
            _, _, test_pred_returns, _, _ = self._fit_and_predict_lstm_split(
                X_windows,
                y_returns,
                train_idx=full_train_idx,
                eval_windows=X_windows[test_idx],
                max_epochs=retrain_epochs,
                seed=100 + fold_number,
            )
            test_true = y_prices[test_idx]
            test_pred = self._returns_to_prices(base_closes[test_idx], test_pred_returns)
            naive_pred = naive_prices[test_idx]
            test_dates = [str(feat_df.index[idx].date()) for idx in target_first[test_idx]]
            oos_predictions.update(zip(test_dates, map(float, test_pred[:, 0])))

            fold_results.append(
                self._build_fold_result(
                    fold_number=fold_number,
                    test_start=test_start,
                    test_end=test_end,
                    test_true=test_true,
                    test_pred=test_pred,
                    naive_pred=naive_pred,
                    samples={
                        "train": int(len(full_train_idx)),
                        "val": int(len(val_idx)),
                        "test": int(len(test_idx)),
                    },
                    best_epoch=fold_best_epoch,
                    val_true=val_true,
                    val_pred=val_pred,
                )
            )
            all_val_true.append(val_true)
            all_val_pred.append(val_pred)
            all_test_true.append(test_true)
            all_test_pred.append(test_pred)
            all_naive_pred.append(naive_pred)

        best_epoch = max(min_retrain_epochs, int(round(float(np.median(best_epochs)))))
        metrics = self._build_walk_forward_metrics(
            model_name="LSTM",
            fold_results=fold_results,
            all_test_true=all_test_true,
            all_test_pred=all_test_pred,
            all_naive_pred=all_naive_pred,
            oos_predictions=oos_predictions,
            all_val_true=all_val_true,
            all_val_pred=all_val_pred,
            best_epoch=best_epoch,
        )
        metrics["feature_names"] = feature_names

        # 실제 미래 예측은 최신 정보까지 활용하되 최근 15% 검증 구간으로 조기 종료를 함께 적용합니다.
        all_indices = np.arange(len(X_windows))
        final_val_cutoff = int(len(data) * 0.85)
        final_train_idx = np.flatnonzero(target_last < final_val_cutoff)
        final_val_idx = np.flatnonzero(target_first >= final_val_cutoff)
        if len(final_train_idx) > 0 and len(final_val_idx) > 0:
            _, tuned_epoch, _, _, _ = self._fit_and_predict_lstm_split(
                X_windows,
                y_returns,
                train_idx=final_train_idx,
                val_idx=final_val_idx,
                seed=200,
            )
            final_epochs = max(min_retrain_epochs, int(round((best_epoch + tuned_epoch) / 2)))
        else:
            final_epochs = best_epoch

        latest_window = dataset["latest_window"][None, ...]
        final_model, _, final_pred_returns, X_all, last_seq, target_scaler = self._fit_and_predict_lstm_split(
            X_windows,
            y_returns,
            train_idx=all_indices,
            eval_windows=latest_window,
            max_epochs=final_epochs,
            seed=201,
            return_target_scaler=True,
        )
        last_close = float(data[-1, 0])
        final_preds = self._returns_to_prices(last_close, final_pred_returns[0]).astype(float).tolist()
        try:
            metrics["prediction_intervals"] = self._predict_lstm_mc_dropout(
                final_model, last_seq, target_scaler, last_close,
                n_samples=self.LSTM_MC_SAMPLES,
            )
        except Exception as exc:
            print(f"      ⚠️ LSTM MC Dropout 신뢰구간 계산 생략: {exc}")
        # Integrated Gradients 배경(baseline): 학습에 사용된 시퀀스들의 평균
        baseline_seq = X_all.mean(dim=0, keepdim=True).detach()
        del X_all
        return final_preds, final_model, last_seq, baseline_seq, metrics

    # ── TabPFN 예측 ───────────────────────────
    @staticmethod
    def _tabpfn_predict(features, targets, inputs):
        predictions = []
        for target in targets.T:
            regressor = TabPFNRegressor()
            try:
                regressor.fit(features, target)
                predictions.append(regressor.predict(inputs))
            finally:
                del regressor
                release_cuda_memory()
        return np.column_stack(predictions)

    @staticmethod
    def _tabpfn_predict_distribution(
        features, targets, inputs, return_regressors=False, keep_t1_only=False
    ):
        """TabPFN으로 평균 예측과 10%·50%·90% 분위수 예측 구간을 한 번에 산출하고 즉시 VRAM을 회수합니다."""
        means, q10s, q50s, q90s, regressors = [], [], [], [], []
        has_quantiles = True
        for idx, target in enumerate(targets.T):
            regressor = TabPFNRegressor()
            keep_this = return_regressors and (not keep_t1_only or idx == 0)
            try:
                regressor.fit(features, target)
                if keep_this:
                    regressors.append(regressor)
                used_main = False
                try:
                    out = regressor.predict(inputs, output_type="main", quantiles=[0.1, 0.5, 0.9])
                    if isinstance(out, dict) and "mean" in out and "quantiles" in out:
                        mean_arr = np.asarray(out["mean"], dtype=np.float64).reshape(-1)
                        q_list = out["quantiles"]
                        if isinstance(q_list, list) and len(q_list) == 3:
                            q10 = np.asarray(q_list[0], dtype=np.float64).reshape(-1)
                            q50 = np.asarray(q_list[1], dtype=np.float64).reshape(-1)
                            q90 = np.asarray(q_list[2], dtype=np.float64).reshape(-1)
                        else:
                            q_arr = np.asarray(q_list, dtype=np.float64)
                            if q_arr.ndim == 2 and q_arr.shape[0] == 3:
                                q10, q50, q90 = q_arr[0], q_arr[1], q_arr[2]
                            elif q_arr.ndim == 2 and q_arr.shape[1] == 3:
                                q10, q50, q90 = q_arr[:, 0], q_arr[:, 1], q_arr[:, 2]
                            else:
                                has_quantiles = False
                                q10 = q50 = q90 = mean_arr
                        means.append(mean_arr)
                        q10s.append(q10)
                        q50s.append(q50)
                        q90s.append(q90)
                        used_main = True
                except TypeError:
                    pass
                if not used_main:
                    has_quantiles = False
                    pred = np.asarray(regressor.predict(inputs), dtype=np.float64).reshape(-1)
                    means.append(pred)
                    q10s.append(pred)
                    q50s.append(pred)
                    q90s.append(pred)
            finally:
                if not keep_this:
                    del regressor
                    release_cuda_memory()

        mean_mat = np.column_stack(means)
        quantiles = (
            {
                "q10": np.column_stack(q10s),
                "q50": np.column_stack(q50s),
                "q90": np.column_stack(q90s),
            }
            if has_quantiles else None
        )
        if return_regressors:
            return mean_mat, quantiles, regressors
        return mean_mat, quantiles

    @staticmethod
    def _normalize_tabpfn_window(window: np.ndarray) -> np.ndarray:
        """
        TabPFN 입력 윈도우(look_back, 6)를 윈도우 마지막 날 기준으로 정규화합니다.
        feat_cols 순서: ['Close', 'USD_KRW', 'SOX_Index', 'RSI', 'EMA20', 'Volume']
        - 가격·지표·거래량(0, 1, 2, 4, 5): 마지막 시점 종가/지표 대비 상대 변화율
          (단, EMA20은 동일 시점 Close 대비 괴리율 대신 마지막 Close 대비 비율로 통일)
        - RSI(3): 0~100 범위를 [-0.5, 0.5]로 스케일링
        """
        norm = window.astype(np.float64).copy()
        last_close = max(abs(norm[-1, 0]), 1e-8)
        norm[:, 0] = norm[:, 0] / last_close - 1.0
        norm[:, 4] = norm[:, 4] / last_close - 1.0
        for col in (1, 2):
            anchor = max(abs(norm[-1, col]), 1e-8)
            norm[:, col] = norm[:, col] / anchor - 1.0
        norm[:, 3] = (norm[:, 3] - 50.0) / 100.0
        vol_mean = max(float(np.mean(np.abs(norm[:, 5]))), 1e-8)
        norm[:, 5] = norm[:, 5] / vol_mean - 1.0
        return norm.flatten().astype(np.float32)

    @classmethod
    def _build_tabpfn_feature_frame(cls, df: pd.DataFrame):
        """TabPFN에 최적화된 스케일 불변 요약 테이블 피처와 의미별 피처 그룹을 생성합니다."""
        work = cls._enrich_technical_features(df)
        close = work["Close"].astype(float)
        safe_close = close.replace(0, np.nan)
        feats = pd.DataFrame(index=work.index)

        # 1) 단기 모멘텀 (1~5일)
        feats["ret_1d"] = close.pct_change(1)
        feats["ret_3d"] = close.pct_change(3)
        feats["ret_5d"] = close.pct_change(5)
        if "Open" in work.columns:
            open_s = work["Open"].astype(float).replace(0, np.nan)
            feats["oc_ret"] = close / open_s - 1.0

        # 2) 중기 추세 (10~60일·이동평균 이격)
        feats["ret_10d"] = close.pct_change(10)
        feats["ret_20d"] = close.pct_change(20)
        feats["ret_60d"] = close.pct_change(60)
        feats["ema20_gap"] = close / work["EMA20"].replace(0, np.nan) - 1.0
        feats["ema60_gap"] = close / work["EMA60"].replace(0, np.nan) - 1.0
        feats["ma_trend"] = work["EMA20"] / work["EMA60"].replace(0, np.nan) - 1.0

        # 3) 변동성·낙폭·볼린저 위치
        feats["atr_pct"] = work["ATR_PCT"]
        feats["vol20_std"] = close.pct_change().rolling(20).std()
        roll_high20 = close.rolling(20).max().replace(0, np.nan)
        roll_low20 = close.rolling(20).min()
        feats["high20_dd"] = close / roll_high20 - 1.0
        ma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        bb_span = (4.0 * std20).replace(0, np.nan)
        feats["bb_pos"] = (close - (ma20 - 2.0 * std20)) / bb_span
        if {"High", "Low"}.issubset(work.columns):
            feats["hl_range_pct"] = (work["High"].astype(float) - work["Low"].astype(float)) / safe_close
        else:
            span20 = (roll_high20 - roll_low20).replace(0, np.nan)
            feats["hl_range_pct"] = (close - roll_low20) / span20

        # 4) 기술지표 (RSI·MACD)
        feats["rsi_norm"] = (work["RSI"] - 50.0) / 100.0
        feats["rsi_chg5"] = (work["RSI"] - work["RSI"].shift(5)) / 100.0
        feats["macd_osc_pct"] = work["MACD_OSC_PCT"]

        # 5) 거래량
        if "Volume" in work.columns and work["Volume"].astype(float).abs().sum() > 0:
            vol = work["Volume"].astype(float)
            vol5 = vol.rolling(5).mean()
            vol20 = vol.rolling(20).mean().replace(0, np.nan)
            feats["vol_ratio_5_20"] = np.log1p(np.clip((vol5 / vol20).fillna(1.0), 0.0, 20.0))
            feats["vol_spike"] = np.clip((vol / vol20) - 1.0, -1.0, 10.0)

        # 6) 환율 & 섹터 대표 지수 (SOX / QQQ / XLF 등)
        if "USD_KRW" in work.columns:
            fx = work["USD_KRW"].astype(float)
            feats["fx_ret_5d"] = fx.pct_change(5)
            feats["fx_ret_20d"] = fx.pct_change(20)
        sec_col = "SECTOR_INDEX" if "SECTOR_INDEX" in work.columns else ("SOX_Index" if "SOX_Index" in work.columns else None)
        sec_label = df.attrs.get("sector_benchmark_label") or "반도체(SOX)"
        if sec_col is not None:
            sec_s = work[sec_col].astype(float)
            feats["sector_ret_5d"] = sec_s.pct_change(5)
            feats["sector_ret_20d"] = sec_s.pct_change(20)
            feats["sector_rel_20d"] = feats["ret_20d"] - feats["sector_ret_20d"]

        # 7) 시장·거시 (KOSPI/S&P500, VIX, 미국채 10년)
        if "MARKET_INDEX" in work.columns:
            mkt = work["MARKET_INDEX"].astype(float)
            feats["mkt_ret_5d"] = mkt.pct_change(5)
            feats["mkt_ret_20d"] = mkt.pct_change(20)
            feats["rel_strength_20d"] = feats["ret_20d"] - feats["mkt_ret_20d"]
        if "VIX" in work.columns:
            vix = work["VIX"].astype(float)
            feats["vix_level"] = vix / 100.0
            feats["vix_ret_5d"] = vix.pct_change(5)
        if "US10Y" in work.columns:
            us10y = work["US10Y"].astype(float)
            feats["us10y_chg_5d"] = us10y.diff(5) / 10.0

        # 8) 요일 (순환 인코딩)
        if isinstance(work.index, pd.DatetimeIndex):
            dow = work.index.day_of_week.astype(float)
            feats["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
            feats["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)

        feats = feats.replace([np.inf, -np.inf], np.nan)
        valid_mask = feats.notna().all(axis=1)
        feats = feats.loc[valid_mask]
        closes = close.loc[valid_mask]

        group_defs = {
            "단기 모멘텀(1~5일)": ["ret_1d", "ret_3d", "ret_5d", "oc_ret"],
            "중기 추세(10~60일·이평)": ["ret_10d", "ret_20d", "ret_60d", "ema20_gap", "ema60_gap", "ma_trend"],
            "변동성·낙폭(ATR·BB)": ["atr_pct", "vol20_std", "high20_dd", "bb_pos", "hl_range_pct"],
            "기술지표(RSI·MACD)": ["rsi_norm", "rsi_chg5", "macd_osc_pct"],
            "거래량": ["vol_ratio_5_20", "vol_spike"],
            "환율(USD/KRW)": ["fx_ret_5d", "fx_ret_20d"],
            f"섹터({sec_label})": ["sector_ret_5d", "sector_ret_20d", "sector_rel_20d"],
            "시장·거시(지수·VIX·금리)": ["mkt_ret_5d", "mkt_ret_20d", "rel_strength_20d", "vix_level", "vix_ret_5d", "us10y_chg_5d"],
            "요일(캘린더)": ["dow_sin", "dow_cos"],
        }
        cols = list(feats.columns)
        feature_groups = {
            label: [cols.index(c) for c in members if c in cols]
            for label, members in group_defs.items()
        }
        feature_groups = {k: v for k, v in feature_groups.items() if v}
        return feats, closes, feature_groups

    @staticmethod
    def _tabpfn_group_permutation_importance(
        regressor_t1,
        X_val: np.ndarray,
        y_val_t1: np.ndarray,
        feature_groups: dict,
        n_repeats: int = 2,
        seed: int = 42,
    ) -> dict:
        """마지막 OOS 구간에서 피처 그룹별 Permutation Importance(민감도)를 산출합니다."""
        if regressor_t1 is None or len(X_val) < 5 or not feature_groups:
            return {}
        try:
            base_pred = np.asarray(regressor_t1.predict(X_val), dtype=np.float64).reshape(-1)
            base_mae = float(np.mean(np.abs(base_pred - y_val_t1)))
            rng = np.random.default_rng(seed)
            group_names = list(feature_groups.keys())
            blocks = []
            for name in group_names:
                col_indices = feature_groups[name]
                for _ in range(n_repeats):
                    perm_X = X_val.copy()
                    perm_rows = rng.permutation(len(X_val))
                    perm_X[:, col_indices] = perm_X[perm_rows][:, col_indices]
                    blocks.append(perm_X)
            all_perm_X = np.vstack(blocks)
            all_perm_pred = np.asarray(regressor_t1.predict(all_perm_X), dtype=np.float64).reshape(-1)
            n = len(X_val)
            mae_deltas, pred_shifts = {}, {}
            cursor = 0
            for name in group_names:
                deltas, shifts = [], []
                for _ in range(n_repeats):
                    chunk = all_perm_pred[cursor:cursor + n]
                    cursor += n
                    deltas.append(max(0.0, float(np.mean(np.abs(chunk - y_val_t1))) - base_mae))
                    shifts.append(float(np.mean(np.abs(chunk - base_pred))))
                mae_deltas[name] = float(np.mean(deltas))
                pred_shifts[name] = float(np.mean(shifts))

            total_delta = sum(mae_deltas.values())
            raw_scores = mae_deltas if total_delta > 1e-12 else pred_shifts
            total = sum(raw_scores.values())
            if total <= 1e-12:
                return {}
            return {k: round(v / total, 4) for k, v in raw_scores.items()}
        except Exception as exc:
            print(f"      ⚠️ TabPFN Permutation Importance 계산 생략: {exc}")
            return {}

    def predict_tabpfn(self, df: pd.DataFrame):
        """
        시간순 3-fold walk-forward로 TabPFN의 성능을 검증합니다.
        요약 테이블 피처와 기준 종가 대비 수익률 타겟을 학습하고,
        분위수 예측(10%·50%·90%)과 그룹 Permutation Importance XAI를 함께 산출합니다.
        """
        if not TABPFN_AVAILABLE:
            return None, None

        try:
            _ensure_model_auth()
            feat_df, close_series, feature_groups = self._build_tabpfn_feature_frame(df)
            if len(feat_df) < 60:
                raise ValueError("TabPFN 요약 피처 표본이 부족합니다.")

            feat_values = feat_df.to_numpy(dtype=np.float32)
            close_values = close_series.to_numpy(dtype=np.float64)

            all_X, all_y_prices, all_y_returns = [], [], []
            target_first_indices, target_last_indices = [], []
            all_naive = []

            # 행 i-1의 요약 피처(t 시점 마감 확정 정보)로 T+1(i), T+4(i+3), T+7(i+6) 수익률을 예측합니다.
            for i in range(1, len(feat_df) - 6):
                all_X.append(feat_values[i - 1])
                all_y_prices.append(self._horizon_targets(close_values, i))
                all_y_returns.append(self._horizon_returns(close_values, i - 1, i))
                target_first_indices.append(i)
                target_last_indices.append(i + 6)
                last_close = float(close_values[i - 1])
                all_naive.append([last_close, last_close, last_close])

            all_X = np.asarray(all_X, dtype=np.float32)
            all_y_prices = np.asarray(all_y_prices, dtype=np.float32)
            all_y_returns = np.asarray(all_y_returns, dtype=np.float32)
            all_naive = np.asarray(all_naive, dtype=np.float32)
            target_first_indices = np.asarray(target_first_indices)
            target_last_indices = np.asarray(target_last_indices)

            # TabPFN 권장 한도보다 많으면 각 fold의 최신 학습 샘플을 사용합니다.
            max_samples = 1000
            fold_boundaries = self._walk_forward_boundaries(
                len(feat_df), self.WALK_FORWARD_FOLDS
            )
            fold_results = []
            all_test_true, all_test_pred, all_naive_pred = [], [], []
            oos_predictions = {}
            last_fold_xai_bundle = None

            for fold_number, (test_start, test_end) in enumerate(
                fold_boundaries, 1
            ):
                train_indices = np.flatnonzero(target_last_indices < test_start)
                test_indices = np.flatnonzero(
                    (target_first_indices >= test_start)
                    & (target_last_indices < test_end)
                )
                if not len(train_indices) or not len(test_indices):
                    raise ValueError(
                        f"TabPFN walk-forward fold {fold_number}에 빈 구간이 있습니다."
                    )

                train_indices = train_indices[-max_samples:]
                X_train = all_X[train_indices]
                y_train_returns = all_y_returns[train_indices]
                X_test = all_X[test_indices]
                y_test_prices = all_y_prices[test_indices]
                y_test_returns = all_y_returns[test_indices]
                naive_pred = all_naive[test_indices]

                is_last_fold = fold_number == len(fold_boundaries)
                if is_last_fold:
                    predicted_returns, _, fold_regs = self._tabpfn_predict_distribution(
                        X_train, y_train_returns, X_test, return_regressors=True, keep_t1_only=True
                    )
                    last_fold_xai_bundle = (fold_regs[0], X_test, y_test_returns[:, 0])
                    del fold_regs
                else:
                    predicted_returns = self._tabpfn_predict(X_train, y_train_returns, X_test)
                test_predictions = self._returns_to_prices(naive_pred, predicted_returns)

                oos_predictions.update({
                    str(feat_df.index[target_first_indices[idx]].date()): float(pred)
                    for idx, pred in zip(test_indices, test_predictions[:, 0])
                })
                fold_results.append(
                    self._build_fold_result(
                        fold_number=fold_number,
                        test_start=test_start,
                        test_end=test_end,
                        test_true=y_test_prices,
                        test_pred=test_predictions,
                        naive_pred=naive_pred,
                        samples={
                            "train": len(X_train),
                            "test": len(X_test),
                        },
                    )
                )
                all_test_true.append(y_test_prices)
                all_test_pred.append(test_predictions)
                all_naive_pred.append(naive_pred)

            metrics = self._build_walk_forward_metrics(
                model_name="TabPFN",
                fold_results=fold_results,
                all_test_true=all_test_true,
                all_test_pred=all_test_pred,
                all_naive_pred=all_naive_pred,
                oos_predictions=oos_predictions,
            )
            metrics["return_target_test"] = metrics["test"]
            metrics["feature_count"] = int(feat_values.shape[1])

            if last_fold_xai_bundle is not None:
                reg_t1, X_val_t1, y_val_t1 = last_fold_xai_bundle
                tabpfn_fi = self._tabpfn_group_permutation_importance(
                    reg_t1, X_val_t1, y_val_t1, feature_groups
                )
                if tabpfn_fi:
                    metrics["feature_importance"] = tabpfn_fi
                # 최종 예측 학습 전에 XAI용 TabPFN 모델과 VRAM을 즉시 비웁니다.
                del reg_t1, X_val_t1, y_val_t1, last_fold_xai_bundle
                release_cuda_memory("TabPFN XAI 완료")

            # 최종 예측 모델은 검증이 끝난 뒤 전체 과거 데이터를 사용해 평균 + 분위수(10%/50%/90%)를 산출합니다.
            latest_row = feat_values[-1:].reshape(1, -1)
            X_arr = all_X[-max_samples:]
            y_arr = all_y_returns[-max_samples:]
            final_returns_mat, final_quantiles = self._tabpfn_predict_distribution(
                X_arr, y_arr, latest_row
            )
            final_returns = final_returns_mat[0]
            last_close = float(close_values[-1])
            final_predictions = self._returns_to_prices(last_close, final_returns).astype(float).tolist()

            if final_quantiles is not None:
                p10 = self._returns_to_prices(last_close, final_quantiles["q10"][0])
                p50 = self._returns_to_prices(last_close, final_quantiles["q50"][0])
                p90 = self._returns_to_prices(last_close, final_quantiles["q90"][0])
                metrics["prediction_intervals"] = {
                    horizon: {
                        "low": float(min(p10[idx], p50[idx], p90[idx])),
                        "mid": float(p50[idx]),
                        "high": float(max(p10[idx], p50[idx], p90[idx])),
                        "method": "tabpfn_quantiles",
                    }
                    for idx, horizon in enumerate(("T+1", "T+4", "T+7"))
                }

            return final_predictions, metrics

        except Exception as e:
            print(f"      ⚠️ TabPFN 예측 실패: {e}")
            return None, None
        finally:
            release_cuda_memory("TabPFN 완료")

    # ── 피처·시점 기여도 (Integrated Gradients) ──
    def _compute_integrated_gradients(
        self, model, last_seq, baseline_seq=None
    ):
        """T+1 예측에 대한 (seq_len, n_feat) Integrated Gradients 텐서를 반환합니다."""
        model.eval()
        inp = last_seq.clone().float()
        if baseline_seq is None:
            baseline = torch.zeros_like(inp)
        else:
            baseline = baseline_seq.clone().float().to(inp.device)

        n_steps = 50
        alphas = torch.linspace(0.0, 1.0, n_steps, device=inp.device)
        interp = baseline + alphas.view(-1, 1, 1) * (inp - baseline)
        interp = interp.requires_grad_(True)

        # CUDA(cuDNN)에서는 eval() 상태의 LSTM 역전파가 제한되므로 IG 계산 중에만 cuDNN을 비활성화합니다.
        with torch.backends.cudnn.flags(enabled=False):
            outputs = model(interp)[:, 0]
            grads = torch.autograd.grad(outputs.sum(), interp)[0]
        mean_grads = grads.mean(dim=0)
        return ((inp.squeeze(0) - baseline.squeeze(0)) * mean_grads).detach().cpu().numpy()

    def get_lstm_xai(
        self, model, last_seq, baseline_seq=None, feature_names=None
    ) -> dict:
        """피처별 기여도와 시점 구간별(최근/중기/초기) 기여도를 함께 계산합니다."""
        n_feat = int(last_seq.size(-1))
        if not feature_names or len(feature_names) != n_feat:
            default_names = ["Price", "USD_KRW", "SOX Index"]
            feature_names = (
                default_names if n_feat == len(default_names)
                else [f"Feature_{i + 1}" for i in range(n_feat)]
            )
        try:
            ig = self._compute_integrated_gradients(model, last_seq, baseline_seq)
            abs_ig = np.abs(ig)  # (seq_len, n_feat)

            feat_contrib = abs_ig.sum(axis=0)
            feat_total = float(feat_contrib.sum())
            feat_shares = (
                (feat_contrib / feat_total).tolist()
                if feat_total > 0 else [0.0] * len(feature_names)
            )
            feature_importance = dict(zip(feature_names, feat_shares))

            time_contrib = abs_ig.sum(axis=1)  # index 0 = oldest, index -1 = T-1 (most recent)
            time_total = float(time_contrib.sum())
            seq_len = len(time_contrib)
            temporal_importance = []
            top_lags = []
            if time_total > 0 and seq_len > 0:
                norm_time = time_contrib / time_total
                buckets = [
                    ("최근 1~5일", max(0, seq_len - 5), seq_len),
                    ("6~15일 전", max(0, seq_len - 15), max(0, seq_len - 5)),
                    (f"16~{seq_len}일 전", 0, max(0, seq_len - 15)),
                ]
                for label, start_i, end_i in buckets:
                    if end_i > start_i:
                        temporal_importance.append({
                            "bucket": label,
                            "share": round(float(norm_time[start_i:end_i].sum()), 4),
                        })
                top_indices = np.argsort(norm_time)[::-1][:5]
                for idx in top_indices:
                    lag = seq_len - int(idx)
                    top_lags.append({"lag": f"T-{lag}", "share": round(float(norm_time[idx]), 4)})

            return {
                "feature_importance": feature_importance,
                "temporal_importance": temporal_importance,
                "top_lags": top_lags,
            }
        except Exception as e:
            print(f"      ⚠️ Integrated Gradients 계산 실패: {e}")
            return {}

    def get_feature_importance(
        self, model, last_seq, baseline_seq=None, feature_names=None
    ) -> dict:
        """
        PyTorch Integrated Gradients로 T+1 예측에 대한 피처 기여도를 계산합니다.
        """
        return self.get_lstm_xai(
            model, last_seq, baseline_seq=baseline_seq, feature_names=feature_names
        ).get("feature_importance", {})

    # ── V3 단독 실행 리포트 ───────────────────
    @staticmethod
    def _print_model_forecast(
        model_name: str, label_tag: str, preds: list, metrics: dict, result: dict
    ):
        """단일 모델(LSTM 또는 TabPFN)의 예측치와 3-fold 검증 성적을 출력합니다."""
        print(
            f"🔮 {label_tag} 예보: "
            f"[T+1 {result['target_t1']}] {preds[0]:,.2f} | "
            f"[T+4 {result['target_t4']}] {preds[1]:,.2f} | "
            f"[T+7 {result['target_t7']}] {preds[2]:,.2f}"
        )
        test = metrics["test"]
        print(
            f"   ✅ 평가 모델 테스트 오차: MAE {test['mae']:,.2f} | "
            f"RMSE {test['rmse']:,.2f} | MAPE {test['mape']:.2f}% | "
            f"방향 정확도 {test['direction_accuracy']:.2f}%"
        )
        naive = metrics["naive_baseline"]
        compare = metrics["comparison"]
        print(f"   📊 기간별 검증 표본: {metrics.get('test_samples', '확인 불가')}건")
        for horizon in ("T+1", "T+4", "T+7"):
            model_result = test["by_horizon"][horizon]
            baseline = naive["by_horizon"][horizon]
            verdict = "기준 대비 개선" if model_result["mae"] < baseline["mae"] else "기준 미달 또는 동일"
            print(f"      {horizon}: MAE {model_result['mae']:,.2f} / naive {baseline['mae']:,.2f} | "
                  f"방향 {model_result['direction_accuracy']:.2f}% | {verdict}")
        print(
            f"   📏 3-fold naive 기준: MAE {naive['mae']:,.2f} | "
            f"개선율 {compare['mae_improvement_pct']:+.2f}% | "
            f"{f'{model_name} 우수' if compare['beats_naive'] else 'naive 우수'}"
        )
        summary = metrics["fold_summary"]["model"]
        print(
            f"   📊 fold 평균±표준편차: "
            f"MAE {summary['mae']['mean']:,.2f}±{summary['mae']['std']:,.2f} | "
            f"방향 {summary['direction_accuracy']['mean']:.2f}"
            f"±{summary['direction_accuracy']['std']:.2f}%"
        )
        for fold in metrics["folds"]:
            print(
                f"      fold {fold['fold']}: "
                f"{model_name} MAE {fold['test']['mae']:,.2f} / "
                f"naive MAE {fold['naive_baseline']['mae']:,.2f} | "
                f"방향 {fold['test']['direction_accuracy']:.2f}%"
            )

    def run(self):
        """모든 종목에 대해 ML 분석 리포트를 콘솔에 출력합니다."""
        for name, symbol in self.tickers.items():
            try:
                result = self._analyze_stock(name, symbol)
                if not result:
                    continue

                df = result["df"]
                bt_ret = result["bt_ret"]
                sharpe = result["sharpe"]
                mdd = result["mdd"]
                titles = result["titles"]
                news_articles = result["news_articles"]
                preds = result["preds"]
                tabpfn_preds = result["tabpfn_preds"]
                lstm_metrics = result["lstm_metrics"]
                tabpfn_metrics = result["tabpfn_metrics"]

                print(f"{'='*65}")
                print(f"🚀 [AI Agent V3.2 리포트: {name} ({symbol})]")
                print(f"{'='*65}")

                last_p = float(df['Close'].iloc[-1])
                rsi_v  = float(df['RSI'].dropna().iloc[-1])
                trend  = "🔥 과매수" if rsi_v > 70 else ("❄️ 과매도" if rsi_v < 30 else "⚖️ 중립 유지")

                print(f"📊 현재가: {last_p:,.0f} | 추세: {trend} (RSI: {rsi_v:.2f})")
                print(f"📈 전략 수익률: {bt_ret:.2f}% | Sharpe: {sharpe:.2f} | MDD: {mdd:.2f}%")
                if news_articles:
                    for article in news_articles:
                        print(
                            f"      [{article['source']}] "
                            f"{article['content_type']} 분석 | {article['title'][:60]}..."
                        )
                else:
                    for i, title in enumerate(titles[:2]):
                        print(f"      {i+1}. {title[:50]}...")

                # ── LSTM 예측 출력 ──
                self._print_model_forecast("LSTM", "[LSTM]  ", preds, lstm_metrics, result)

                # ── TabPFN 예측 출력 ──
                if tabpfn_preds:
                    self._print_model_forecast("TabPFN", "[TabPFN]", tabpfn_preds, tabpfn_metrics, result)
                    diff1 = tabpfn_preds[0] - preds[0]
                    print(f"   📐 모델 차이(T+1): {diff1:+,.2f} ({'TabPFN 높음' if diff1 > 0 else 'LSTM 높음'})")
                else:
                    print(f"🔮 [TabPFN] 예보: 사용 불가")

                print(f"{'='*65}\n")

            except Exception as e:
                print(f"❌ {name} 분석 실패: {e}")
                traceback.print_exc()

    # ── llm_stock.py 연동용 반환 메서드 ──────
    def run_and_return(self) -> dict:
        """
        분석 결과를 딕셔너리로 반환합니다.
        llm_stock.py 의 StockAIAgentV4 에서 호출됩니다.

        Returns:
            {
                ticker_name: {
                    "df": DataFrame,
                    "symbol": str,
                    "bt_ret": float,
                    "sharpe": float,
                    "mdd": float,
                    "analysis_id": int,
                    "titles": list[str],
                    "preds": list[float],
                    "tabpfn_preds": list[float] | None,
                    "lstm_metrics": dict,
                    "tabpfn_metrics": dict | None,
                    "model": LSTMModel,
                    "l_seq": Tensor,
                    "baseline_seq": Tensor,  # IG 배경 시퀀스 (학습 구간 평균)
                }
            }
        """
        results = {}
        self.analysis_failures = {}
        for name, symbol in self.tickers.items():
            try:
                result = self._analyze_stock(name, symbol)
                if result:
                    results[name] = result
                else:
                    self.analysis_failures[name] = '분석 데이터 부족'
            except Exception as e:
                self.analysis_failures[name] = str(e)
                print(f"❌ {name} ML 분석 실패: {e}")
                traceback.print_exc()

        return results


# ──────────────────────────────────────────────
# 단독 실행
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    agent = StockAIAgentV3()
    agent.run()
    from cleanup_history import maintain_history
    maintain_history(agent.db_path)
