# -*- coding: utf-8 -*-
"""Regression and unit tests for upgraded ML, LLM, and dashboard API features."""
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import app
import ml_stock
from forecast_tracking import llm_decision_history
from llm_stock import MarketAgentSimulator, StockAIAgentV4
from ml_stock import StockAIAgentV3
from news_selection import select_news


def _make_synthetic_df(n=240, symbol="005930.KS"):
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", periods=n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.014, n)))
    df = pd.DataFrame({
        "Open": close * (1.0 + rng.normal(0.0, 0.004, n)),
        "High": close * (1.0 + np.abs(rng.normal(0.009, 0.004, n))),
        "Low": close * (1.0 - np.abs(rng.normal(0.009, 0.004, n))),
        "Close": close,
        "Volume": rng.integers(500_000, 3_000_000, n).astype(float),
        "USD_KRW": 1350.0 + np.cumsum(rng.normal(0.0, 2.5, n)),
        "SOX_Index": 5000.0 + np.cumsum(rng.normal(0.0, 35.0, n)),
        "MARKET_INDEX": 2600.0 + np.cumsum(rng.normal(0.0, 12.0, n)),
        "VIX": np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.35, n)), 10.0, 50.0),
        "US10Y": np.clip(4.2 + np.cumsum(rng.normal(0.0, 0.02, n)), 2.0, 6.0),
    }, index=dates)
    df.attrs["symbol"] = symbol
    df.attrs["market_index_label"] = "KOSPI" if symbol.endswith((".KS", ".KQ")) else "S&P500"
    return df


class UpgradeFeatureTests(unittest.TestCase):
    def test_lstm_multifeature_mc_dropout_and_temporal_xai(self):
        df = _make_synthetic_df(220, "005930.KS")
        agent = StockAIAgentV3.__new__(StockAIAgentV3)
        agent.device = torch.device("cpu")
        agent.LSTM_MAX_EPOCHS = 6
        agent.LSTM_MC_SAMPLES = 10

        preds, model, lseq, bseq, metrics = agent.predict_multi_step(df)
        self.assertEqual(len(preds), 3)
        self.assertIn("KOSPI", metrics["feature_names"])
        self.assertIn("VIX", metrics["feature_names"])
        self.assertIn("Volume", metrics["feature_names"])
        self.assertIn("prediction_intervals", metrics)
        for h in ("T+1", "T+4", "T+7"):
            iv = metrics["prediction_intervals"][h]
            self.assertLessEqual(iv["low"], iv["mid"])
            self.assertLessEqual(iv["mid"], iv["high"])

        xai = agent.get_lstm_xai(model, lseq, bseq, feature_names=metrics["feature_names"])
        self.assertAlmostEqual(sum(xai["feature_importance"].values()), 1.0, places=3)
        self.assertGreaterEqual(len(xai["temporal_importance"]), 2)
        self.assertAlmostEqual(sum(t["share"] for t in xai["temporal_importance"]), 1.0, places=2)
        self.assertEqual(len(xai["top_lags"]), 5)

    def test_tabpfn_summary_features_quantiles_and_group_xai(self):
        df = _make_synthetic_df(220, "NVDA")
        agent = StockAIAgentV3.__new__(StockAIAgentV3)
        feat_df, closes, groups = agent._build_tabpfn_feature_frame(df)
        self.assertGreater(feat_df.shape[1], 20)
        self.assertFalse(feat_df.isna().any().any())
        self.assertIn("시장·거시(지수·VIX·금리)", groups)

        # Verify scale invariance for price-scaled copy
        df_scaled = df.copy()
        for col in ("Open", "High", "Low", "Close", "Volume", "USD_KRW", "SOX_Index", "MARKET_INDEX"):
            df_scaled[col] = df_scaled[col] * 25.0
        feat_scaled, _, _ = agent._build_tabpfn_feature_frame(df_scaled)
        np.testing.assert_allclose(feat_df.to_numpy(), feat_scaled.to_numpy(), atol=1e-4)

        class FakeTabPFN:
            def fit(self, X, y):
                self.w = np.linspace(0.002, -0.002, X.shape[1])
                return self

            def predict(self, X, *, output_type="mean", quantiles=None):
                mean = X @ self.w
                if output_type == "main":
                    return {"mean": mean, "quantiles": [mean - 0.015, mean, mean + 0.015]}
                return mean

        with patch.object(ml_stock, "TabPFNRegressor", FakeTabPFN), patch.object(ml_stock, "_ensure_model_auth", lambda: None):
            preds, metrics = agent.predict_tabpfn(df)
        self.assertEqual(len(preds), 3)
        self.assertIn("prediction_intervals", metrics)
        self.assertLess(metrics["prediction_intervals"]["T+1"]["low"], metrics["prediction_intervals"]["T+1"]["high"])
        self.assertIn("feature_importance", metrics)
        self.assertAlmostEqual(sum(metrics["feature_importance"].values()), 1.0, places=2)

    def test_non_semiconductor_news_topics(self):
        now = datetime(2026, 9, 17, tzinfo=timezone.utc)
        make_entry = lambda title: {
            "title": title,
            "published": format_datetime(now - timedelta(days=1)),
            "source": {"title": "Reuters"},
            "link": "https://example.com/a",
            "summary": "",
        }
        selected = select_news(
            [make_entry("Kakao AI cloud partnership wins analyst price target upgrade")],
            "Kakao",
            ("Reuters",),
            limit=2,
            now=now,
            symbol="035720.KS",
        )
        self.assertEqual(len(selected), 1)
        rejected = select_news(
            [make_entry("Apple reveals new phone color options")],
            "애플",
            ("Reuters",),
            limit=2,
            now=now,
            symbol="AAPL",
        )
        self.assertEqual(len(rejected), 0)

    def test_stock_context_includes_fundamentals_intervals_and_xai(self):
        df = _make_synthetic_df(60, "NVDA")
        df["RSI"] = 55.0
        agent = StockAIAgentV4.__new__(StockAIAgentV4)
        data = {
            "df": df,
            "symbol": "NVDA",
            "data_date": "2026-09-01",
            "target_t1": "2026-09-02",
            "target_t4": "2026-09-07",
            "target_t7": "2026-09-10",
            "preds": [110.0, 112.0, 115.0],
            "tabpfn_preds": [109.0, 111.0, 113.0],
            "fundamentals": {
                "trailing_pe": 42.5,
                "forward_pe": 31.2,
                "price_to_book": 28.1,
                "fifty_two_week_pos_pct": 85.0,
                "next_earnings_date": "2026-09-04",
                "earnings_d_day": 3,
            },
            "lstm_metrics": {
                "prediction_intervals": {"T+1": {"low": 107.0, "mid": 110.0, "high": 113.0}},
                "feature_importance": {"Price": 0.6, "VIX": 0.4},
                "temporal_importance": [{"bucket": "최근 1~5일", "share": 0.55}],
            },
            "tabpfn_metrics": {
                "prediction_intervals": {"T+1": {"low": 106.0, "mid": 109.0, "high": 112.0}},
                "feature_importance": {"단기 모멘텀(1~5일)": 0.5, "변동성·낙폭(ATR·BB)": 0.5},
            },
        }
        current, pred_info = agent._stock_context(data)
        self.assertIn("PER 42.5", current)
        self.assertIn("실적발표 임박", current)
        self.assertIn("10~90% 구간", pred_info)
        self.assertIn("시점별 기여도", pred_info)
        self.assertIn("TabPFN T+1 피처 그룹 기여도", pred_info)

    def test_llm_decision_history_and_flask_new_endpoints(self):
        with tempfile.TemporaryDirectory() as td:
            db_file = str(Path(td) / "upgrade.db")

            def mk_conn():
                c = sqlite3.connect(db_file)
                c.row_factory = sqlite3.Row
                return c

            conn = mk_conn()
            conn.execute("""
                CREATE TABLE analysis_log (
                    id INTEGER PRIMARY KEY, timestamp TEXT, timestamp_utc TEXT, name TEXT, symbol TEXT,
                    last_close REAL, rsi REAL, trend TEXT, support REAL, resistance REAL,
                    usd_krw REAL, sox REAL, pred_low REAL, pred_high REAL,
                    lstm_t1 REAL, lstm_t4 REAL, lstm_t7 REAL,
                    tabpfn_t1 REAL, tabpfn_t4 REAL, tabpfn_t7 REAL,
                    lstm_metrics_json TEXT, tabpfn_metrics_json TEXT, risk_score INTEGER,
                    data_date TEXT, target_t1 TEXT, target_t4 TEXT, target_t7 TEXT,
                    t1_actual_close REAL, t1_evaluated_at TEXT, news_sources_json TEXT, fundamentals_json TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE persona_discussion_log (
                    id INTEGER PRIMARY KEY, timestamp TEXT, ticker_name TEXT, persona TEXT,
                    opinion TEXT, score REAL, run_id TEXT, analysis_id INTEGER, analysis_status TEXT
                )
            """)
            conn.execute(
                "INSERT INTO analysis_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (1, "2026-09-01 08:00:00", "2026-08-31T23:00:00+00:00", "삼성전자", "005930.KS",
                 70000, 48.0, "중립", 68000, 73000, 1350, 5000, 70500, 72000,
                 71000, 71500, 72000, 70800, 71200, 71800, "{}", "{}", 4,
                 "2026-08-31", "2026-09-01", "2026-09-04", "2026-09-09",
                 72000, "2026-09-01 16:00:00", json.dumps([{"id": "N1", "title": "실적 호조", "source": "Reuters"}]),
                 json.dumps({"trailing_pe": 14.5, "next_earnings_date": "2026-10-30"})),
            )
            conn.execute(
                "INSERT INTO persona_discussion_log VALUES (?,?,?,?,?,?,?,?,?)",
                (1, "2026-09-01 08:10:00", "삼성전자", "최종결정자", "[요약] 상승 우세", 0.35, "r1", 1, "complete"),
            )
            conn.commit()
            perf = llm_decision_history(conn, "삼성전자", horizon=1)
            self.assertEqual(perf["summary"]["hit_rate_pct"], 100.0)
            conn.close()

            client = app.app.test_client()
            with patch.object(app, "get_connection", mk_conn), \
                 patch.object(app, "start_price_poller", lambda: None), \
                 patch.object(MarketAgentSimulator, "answer_followup_question", return_value="반론 시나리오 답변"):
                # t1-history includes llm_summary
                r_hist = client.get("/api/stock/삼성전자/t1-history?horizon=1")
                self.assertEqual(r_hist.status_code, 200)
                self.assertEqual(r_hist.json["llm_summary"]["hits"], 1)

                # Q&A endpoint
                r_qa = client.post(
                    "/api/stock/삼성전자/ai/ask",
                    json={"question": "핵심 반론을 알려줘", "mode": "simple"},
                    environ_overrides={"REMOTE_ADDR": "127.0.0.1"},
                )
                self.assertEqual(r_qa.status_code, 200)
                self.assertEqual(r_qa.json["answer"], "반론 시나리오 답변")

                # Watchlist add & remove
                r_add = client.post(
                    "/api/watchlist",
                    json={"name": "카카오", "symbol": "035720.KS", "currency": "KRW", "exchange": "KRX"},
                    environ_overrides={"REMOTE_ADDR": "127.0.0.1"},
                )
                self.assertEqual(r_add.status_code, 201)
                self.assertEqual(r_add.json["count"], 7)
                r_del = client.delete(
                    "/api/watchlist/035720.KS",
                    environ_overrides={"REMOTE_ADDR": "127.0.0.1"},
                )
                self.assertEqual(r_del.status_code, 200)
                self.assertEqual(r_del.json["count"], 6)

                # Schedule endpoint
                r_sc = client.post(
                    "/api/schedule",
                    json={"enabled": True, "run_time": "16:20", "mode": "simple"},
                    environ_overrides={"REMOTE_ADDR": "127.0.0.1"},
                )
                self.assertEqual(r_sc.status_code, 200)
                self.assertTrue(r_sc.json["enabled"])


if __name__ == "__main__":
    unittest.main()
